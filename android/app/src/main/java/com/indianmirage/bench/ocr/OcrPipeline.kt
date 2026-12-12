package com.indianmirage.bench.ocr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/*
 * Indian Mirage OCR pipeline for Android: photo (BGR Mat) -> text boxes -> line crops -> text.
 *
 * A line-by-line port of src/indian_mirage/onnx_ocr.py (which itself copies PaddleX's OCR
 * pipeline), so the phone reads what the Python pipeline reads. Uses OpenCV 4.10 (the same
 * version as the Python checks) and ONNX Runtime. Nothing here touches android.* classes.
 *
 * Adapted from PaddleX, Apache License 2.0, Copyright (c) 2024 PaddlePaddle Authors.
 */

/** The <name>.json written next to each .onnx by scripts/export_onnx.py. */
class ModelInfo(json: String) {
    private val o = JSONObject(json)
    val name: String = o.optString("model_name")
    val kind: String = o.optString("kind")
    val mean: DoubleArray = doubles("mean", doubleArrayOf(0.485, 0.456, 0.406))
    val std: DoubleArray = doubles("std", doubleArrayOf(0.229, 0.224, 0.225))
    val scale: Double = o.optDouble("scale", 1.0 / 255.0)
    val maxCandidates: Int = o.optInt("max_candidates", 1000)
    val characters: List<String> = buildList {
        val arr = o.optJSONArray("characters")
        if (arr != null) for (i in 0 until arr.length()) add(arr.getString(i))
    }
    val useSpaceChar: Boolean = o.optBoolean("use_space_char", true)
    val rgb: Boolean = o.optString("img_mode", "BGR").uppercase() == "RGB"

    private fun doubles(key: String, default: DoubleArray): DoubleArray {
        val arr = o.optJSONArray(key) ?: return default
        return DoubleArray(arr.length()) { arr.getDouble(it) }
    }
}

/** ONNX Runtime settings: threads (0 = ONNX Runtime decides) and execution provider. */
data class RunOptions(val threads: Int = 0, val provider: String = "CPU")

fun makeSession(env: OrtEnvironment, model: ByteArray, run: RunOptions): OrtSession {
    val opts = OrtSession.SessionOptions()
    opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    when (run.provider) {
        "XNNPACK" -> {
            val t = if (run.threads > 0) run.threads else 4
            opts.addXnnpack(mapOf("intra_op_num_threads" to t.toString()))
            opts.setIntraOpNumThreads(1)  // XNNPACK runs its own thread pool
        }
        "NNAPI" -> {
            opts.addNnapi()
            if (run.threads > 0) opts.setIntraOpNumThreads(run.threads)
        }
        else -> if (run.threads > 0) opts.setIntraOpNumThreads(run.threads)
    }
    return env.createSession(model, opts)
}

class TextBox(val box: Array<IntArray>, var text: String = "", var score: Float = 0f, val detScore: Double = 0.0)

class OcrResult(
    val boxes: List<TextBox>,
    val lines: List<String>,
    val timingMs: LinkedHashMap<String, Double>,
    val detInput: IntArray,
)

private fun ms(start: Long, end: Long) = (end - start) / 1e6

// ---------------- detection ----------------

/** (limitSideLen, limitType) for one photo: long side above detMaxSide is shrunk to it. */
fun detLimits(width: Int, height: Int, detMaxSide: Int): Pair<Int, String> =
    if (detMaxSide > 0 && max(width, height) > detMaxSide) Pair(detMaxSide, "max") else Pair(64, "min")

/** PaddleX DetResizeForTest type 0: aspect kept, sides rounded (half to even) to multiples of 32. */
fun detResize(img: Mat, limitSideLen: Int, limitType: String, maxSideLimit: Int = 4000): Mat {
    val h = img.rows()
    val w = img.cols()
    var ratio = when (limitType) {
        "max" -> if (max(h, w) > limitSideLen) limitSideLen.toDouble() / max(h, w) else 1.0
        "min" -> if (min(h, w) < limitSideLen) limitSideLen.toDouble() / min(h, w) else 1.0
        else -> limitSideLen.toDouble() / max(h, w)
    }
    var rh = (h * ratio).toInt()
    var rw = (w * ratio).toInt()
    if (max(rh, rw) > maxSideLimit) {
        ratio = maxSideLimit.toDouble() / max(rh, rw)
        rh = (rh * ratio).toInt()
        rw = (rw * ratio).toInt()
    }
    rh = max((Math.rint(rh / 32.0) * 32).toInt(), 32)
    rw = max((Math.rint(rw / 32.0) * 32).toInt(), 32)
    if (rh == h && rw == w) return img
    val out = Mat()
    Imgproc.resize(img, out, Size(rw.toDouble(), rh.toDouble()))
    return out
}

/** BGR uint8 H x W x 3 -> 1 x 3 x H x W float32, (v * scale - mean) / std per channel. */
fun detNormalize(img: Mat, info: ModelInfo): FloatArray {
    val h = img.rows()
    val w = img.cols()
    val bytes = ByteArray(h * w * 3)
    img.get(0, 0, bytes)
    val out = FloatArray(3 * h * w)
    // computed in double, used in float32, like numpy does with a Python float
    val alpha = FloatArray(3) { (info.scale / info.std[it]).toFloat() }
    val beta = FloatArray(3) { (-info.mean[it] / info.std[it]).toFloat() }
    val plane = h * w
    for (i in 0 until plane) {
        for (c in 0 until 3) {
            val v = (bytes[i * 3 + c].toInt() and 0xFF).toFloat()
            out[c * plane + i] = v * alpha[c] + beta[c]
        }
    }
    return out
}

/** Minimum-area rectangle, corners TL, TR, BR, BL, and its short side. */
fun getMiniBoxes(points: MatOfPoint2f): Pair<List<FloatArray>, Double> {
    val rect = Imgproc.minAreaRect(points)
    val bp = Mat()
    Imgproc.boxPoints(rect, bp)
    val pts = (0 until 4).map { floatArrayOf(bp.get(it, 0)[0].toFloat(), bp.get(it, 1)[0].toFloat()) }
        .sortedBy { it[0] }
    val (i1, i4) = if (pts[1][1] > pts[0][1]) Pair(0, 1) else Pair(1, 0)
    val (i2, i3) = if (pts[3][1] > pts[2][1]) Pair(2, 3) else Pair(3, 2)
    bp.release()
    return Pair(listOf(pts[i1], pts[i2], pts[i3], pts[i4]), min(rect.size.width, rect.size.height))
}

private fun mat2f(points: List<FloatArray>): MatOfPoint2f =
    MatOfPoint2f(*points.map { Point(it[0].toDouble(), it[1].toDouble()) }.toTypedArray())

/** Mean probability inside the box (PaddleX box_score_fast). */
fun boxScoreFast(pred: Mat, box: List<FloatArray>): Double {
    val h = pred.rows()
    val w = pred.cols()
    val xs = box.map { it[0] }
    val ys = box.map { it[1] }
    val xmin = max(0, min(floor(xs.min()).toInt(), w - 1))
    val xmax = max(0, min(ceil(xs.max()).toInt(), w - 1))
    val ymin = max(0, min(floor(ys.min()).toInt(), h - 1))
    val ymax = max(0, min(ceil(ys.max()).toInt(), h - 1))
    val mask = Mat.zeros(ymax - ymin + 1, xmax - xmin + 1, CvType.CV_8UC1)
    val shifted = MatOfPoint(*box.map {
        Point((it[0] - xmin.toFloat()).toInt().toDouble(), (it[1] - ymin.toFloat()).toInt().toDouble())
    }.toTypedArray())
    Imgproc.fillPoly(mask, listOf(shifted), Scalar(1.0))
    val sub = pred.submat(ymin, ymax + 1, xmin, xmax + 1)
    val score = Core.mean(sub, mask).`val`[0]
    mask.release(); shifted.release(); sub.release()
    return score
}

/** Grow a box by area * ratio / perimeter (DB unclip), then its minimum-area rectangle. */
fun unclip(box: List<FloatArray>, unclipRatio: Double): List<LongArray> {
    val m = mat2f(box)
    val area = Imgproc.contourArea(m)
    val length = Imgproc.arcLength(m, true)
    m.release()
    if (length == 0.0) return emptyList()
    val distance = area * unclipRatio / length
    return ClipperOffset.stripCollinear(ClipperOffset.offsetRound(box, distance))
}

/** PaddleX DBPostProcess, quad boxes, fast score: probability map -> boxes in photo pixels. */
fun dbBoxes(
    pred: FloatArray, height: Int, width: Int, srcW: Int, srcH: Int,
    thresh: Double, boxThresh: Double, unclipRatio: Double, maxCandidates: Int, minSize: Int = 3,
): List<Pair<Array<IntArray>, Double>> {
    val predMat = Mat(height, width, CvType.CV_32FC1)
    predMat.put(0, 0, pred)
    // numpy compares the float32 map with the threshold cast to float32
    val threshF = thresh.toFloat()
    val maskBytes = ByteArray(pred.size) { if (pred[it] > threshF) 255.toByte() else 0.toByte() }
    val mask = Mat(height, width, CvType.CV_8UC1)
    mask.put(0, 0, maskBytes)
    val contours = ArrayList<MatOfPoint>()
    val hierarchy = Mat()
    Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
    // the photo size is a float64 in PaddleX: same types, same rounding
    val widthScale = srcW.toDouble() / width
    val heightScale = srcH.toDouble() / height
    val out = ArrayList<Pair<Array<IntArray>, Double>>()
    for (contour in contours.take(min(contours.size, maxCandidates))) {
        val c2f = MatOfPoint2f(*contour.toArray())
        val (points, sside) = getMiniBoxes(c2f)
        c2f.release()
        if (sside < minSize) continue
        val score = boxScoreFast(predMat, points)
        if (boxThresh > score) continue
        val grown = unclip(points, unclipRatio)
        if (grown.isEmpty()) continue
        val g2f = MatOfPoint2f(*grown.map { Point(it[0].toDouble(), it[1].toDouble()) }.toTypedArray())
        val (box, sside2) = getMiniBoxes(g2f)
        g2f.release()
        if (sside2 < minSize + 2) continue
        val ints = Array(4) { i ->
            val x = max(0.0, min(Math.rint(box[i][0].toDouble() * widthScale), srcW.toDouble()))
            val y = max(0.0, min(Math.rint(box[i][1].toDouble() * heightScale), srcH.toDouble()))
            intArrayOf(x.toInt(), y.toInt())
        }
        out.add(Pair(ints, score))
    }
    contours.forEach { it.release() }
    predMat.release(); mask.release(); hierarchy.release()
    return out
}

/** Top to bottom, then left to right within 10 px of height (PaddleX SortQuadBoxes). */
fun <T> sortQuadBoxes(items: List<T>, corner: (T) -> IntArray): List<T> {
    val out = items.sortedWith(compareBy({ corner(it)[1] }, { corner(it)[0] })).toMutableList()
    for (i in 0 until out.size - 1) {
        for (j in i downTo 0) {
            val a = corner(out[j])
            val b = corner(out[j + 1])
            if (kotlin.math.abs(b[1] - a[1]) < 10 && b[0] < a[0]) {
                val t = out[j]; out[j] = out[j + 1]; out[j + 1] = t
            } else {
                break
            }
        }
    }
    return out
}

class Detector(private val env: OrtEnvironment, model: ByteArray, val info: ModelInfo, run: RunOptions) : AutoCloseable {
    private val session = makeSession(env, model, run)
    private val inputName = session.inputNames.first()
    var thresh = 0.3
    var boxThresh = 0.6
    var unclipRatio = 1.5

    fun detect(img: Mat, detMaxSide: Int, timing: MutableMap<String, Double>): Pair<List<Pair<Array<IntArray>, Double>>, IntArray> {
        val t0 = System.nanoTime()
        val srcH = img.rows()
        val srcW = img.cols()
        val (limit, kind) = detLimits(srcW, srcH, detMaxSide)
        val resized = detResize(img, limit, kind)
        val x = detNormalize(resized, info)
        val h = resized.rows()
        val w = resized.cols()
        if (resized !== img) resized.release()
        val t1 = System.nanoTime()
        val pred = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, h.toLong(), w.toLong())).use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                val fb = (res[0] as OnnxTensor).floatBuffer
                FloatArray(fb.remaining()).also { fb.get(it) }
            }
        }
        val t2 = System.nanoTime()
        val boxes = dbBoxes(pred, h, w, srcW, srcH, thresh, boxThresh, unclipRatio, info.maxCandidates)
        val t3 = System.nanoTime()
        timing["det_pre_ms"] = ms(t0, t1)
        timing["det_model_ms"] = ms(t1, t2)
        timing["det_post_ms"] = ms(t2, t3)
        return Pair(boxes, intArrayOf(h, w))
    }

    override fun close() = session.close()
}

// ---------------- crops ----------------

/** One text-line crop for a box, identical to PaddleOCR's pipeline crop (crops.crop_quad). */
fun cropQuad(img: Mat, box: Array<IntArray>): Mat {
    val poly = MatOfPoint2f(*box.map { Point(it[0].toDouble(), it[1].toDouble()) }.toTypedArray())
    val (corners, _) = getMiniBoxes(poly)
    poly.release()
    fun dist(a: FloatArray, b: FloatArray): Float {
        val dx = a[0] - b[0]
        val dy = a[1] - b[1]
        return sqrt(dx * dx + dy * dy)
    }
    val width = max(dist(corners[0], corners[1]), dist(corners[2], corners[3])).toInt()
    val height = max(dist(corners[0], corners[3]), dist(corners[1], corners[2])).toInt()
    val src = mat2f(corners)
    val dst = MatOfPoint2f(Point(0.0, 0.0), Point(width.toDouble(), 0.0),
        Point(width.toDouble(), height.toDouble()), Point(0.0, height.toDouble()))
    val matrix = Imgproc.getPerspectiveTransform(src, dst)
    val crop = Mat()
    if (width > 0 && height > 0) {
        Imgproc.warpPerspective(img, crop, matrix, Size(width.toDouble(), height.toDouble()),
            Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
    }
    src.release(); dst.release(); matrix.release()
    if (crop.rows() > 0 && crop.cols() > 0 && crop.rows().toDouble() / crop.cols() >= 1.5) {
        val turned = Mat()
        Core.rotate(crop, turned, Core.ROTATE_90_COUNTERCLOCKWISE)  // np.rot90
        crop.release()
        return turned
    }
    return crop
}

// ---------------- recognition ----------------

/** PaddleX OCRReisizeNormImg for one crop: 48 px high, width by aspect ratio, padded to >= 320. */
fun recResizeNorm(img: Mat, imgH: Int = 48, baseW: Int = 320): Pair<FloatArray, Int> {
    val h = img.rows()
    val w = img.cols()
    val maxWhRatio = max(baseW.toDouble() / imgH, w * 1.0 / h)
    var imgW = (imgH * maxWhRatio).toInt()
    val resized = Mat()
    val resizedW: Int
    if (imgW > 3200) {
        imgW = 3200
        resizedW = 3200
        Imgproc.resize(img, resized, Size(3200.0, imgH.toDouble()))
    } else {
        val ratio = w / h.toDouble()
        resizedW = if (ceil(imgH * ratio) > imgW) imgW else ceil(imgH * ratio).toInt()
        Imgproc.resize(img, resized, Size(resizedW.toDouble(), imgH.toDouble()))
    }
    val bytes = ByteArray(imgH * resizedW * 3)
    resized.get(0, 0, bytes)
    resized.release()
    val out = FloatArray(3 * imgH * imgW)  // zeros = padding
    val plane = imgH * imgW
    for (y in 0 until imgH) {
        for (x in 0 until resizedW) {
            val p = (y * resizedW + x) * 3
            for (c in 0 until 3) {
                val v = (bytes[p + c].toInt() and 0xFF).toFloat()
                out[c * plane + y * imgW + x] = ((v / 255f) - 0.5f) / 0.5f
            }
        }
    }
    return Pair(out, imgW)
}

/** Greedy CTC: repeats merged, blank (0) dropped; score = mean max probability of the kept steps. */
fun ctcDecode(probs: FloatArray, steps: Int, classes: Int, characters: List<String>): Pair<String, Float> {
    val sb = StringBuilder()
    var sum = 0.0
    var kept = 0
    var prev = -1
    for (t in 0 until steps) {
        var best = 0
        var bestP = probs[t * classes]
        for (k in 1 until classes) {
            val p = probs[t * classes + k]
            if (p > bestP) { bestP = p; best = k }
        }
        if (best != 0 && best != prev) {
            sb.append(characters[best])
            sum += bestP
            kept++
        }
        prev = best
    }
    return Pair(sb.toString(), if (kept > 0) (sum / kept).toFloat() else 0f)
}

class Recognizer(private val env: OrtEnvironment, model: ByteArray, val info: ModelInfo, run: RunOptions) : AutoCloseable {
    private val session = makeSession(env, model, run)
    private val inputName = session.inputNames.first()
    private val characters: List<String> =
        listOf("blank") + info.characters + (if (info.useSpaceChar) listOf(" ") else emptyList())

    /** Crops narrower than this (after resizing to 48 px high) are padded to it. PaddleX uses 320. */
    var minWidth: Int = 320

    /** Each crop on its own (batch 1), as the phone will read. */
    fun read(crop: Mat, timing: MutableMap<String, Double>): Pair<String, Float> {
        val t0 = System.nanoTime()
        val input = if (info.rgb) Mat().also { Imgproc.cvtColor(crop, it, Imgproc.COLOR_BGR2RGB) } else crop
        val (x, w) = recResizeNorm(input, 48, minWidth)
        if (input !== crop) input.release()
        val t1 = System.nanoTime()
        var steps = 0
        var classes = 0
        val probs = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, 48, w.toLong())).use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                val out = res[0] as OnnxTensor
                val shape = out.info.shape
                steps = shape[1].toInt()
                classes = shape[2].toInt()
                val fb = out.floatBuffer
                FloatArray(fb.remaining()).also { fb.get(it) }
            }
        }
        val t2 = System.nanoTime()
        val result = ctcDecode(probs, steps, classes, characters)
        val t3 = System.nanoTime()
        timing["rec_pre_ms"] = (timing["rec_pre_ms"] ?: 0.0) + ms(t0, t1)
        timing["rec_model_ms"] = (timing["rec_model_ms"] ?: 0.0) + ms(t1, t2)
        timing["rec_post_ms"] = (timing["rec_post_ms"] ?: 0.0) + ms(t2, t3)
        return result
    }

    override fun close() = session.close()
}

// ---------------- reading order ----------------

/** One string per visual line, top to bottom, boxes left to right (src/indian_mirage/layout.py). */
fun readingOrder(boxes: List<TextBox>, lineTolerance: Double = 0.5): List<String> {
    data class Item(val x: Double, val cy: Double, val h: Double, val text: String)
    val items = boxes.filter { it.text.isNotEmpty() }.map { b ->
        val xs = b.box.map { it[0].toDouble() }
        val ys = b.box.map { it[1].toDouble() }
        Item(xs.min(), (ys.min() + ys.max()) / 2, ys.max() - ys.min(), b.text)
    }
    if (items.isEmpty()) return emptyList()
    val heights = items.map { it.h }.filter { it > 0 }.sorted()
    val med = when {
        heights.isEmpty() -> 1.0
        heights.size % 2 == 1 -> heights[heights.size / 2]
        else -> (heights[heights.size / 2 - 1] + heights[heights.size / 2]) / 2
    }
    val tol = lineTolerance * med
    val lines = ArrayList<MutableList<Item>>()
    val centres = ArrayList<Double>()
    for (item in items.sortedBy { it.cy }) {
        if (lines.isNotEmpty() && kotlin.math.abs(item.cy - centres.last()) <= tol) {
            lines.last().add(item)
            centres[centres.size - 1] = lines.last().sumOf { it.cy } / lines.last().size
        } else {
            lines.add(mutableListOf(item))
            centres.add(item.cy)
        }
    }
    return lines.map { line -> line.sortedBy { it.x }.joinToString(" ") { it.text } }
}

// ---------------- the whole pipeline ----------------

class OcrPipeline(val detector: Detector, val recognizer: Recognizer) {
    fun run(img: Mat, detMaxSide: Int): OcrResult {
        val timing = LinkedHashMap<String, Double>()
        val t0 = System.nanoTime()
        val (boxes, detInput) = detector.detect(img, detMaxSide, timing)
        val t1 = System.nanoTime()
        val sorted = sortQuadBoxes(boxes) { it.first[0] }
        val crops = ArrayList<Mat>()
        val kept = ArrayList<TextBox>()
        for ((box, score) in sorted) {
            val crop = cropQuad(img, box)
            if (crop.rows() == 0 || crop.cols() == 0) { crop.release(); continue }
            crops.add(crop)
            kept.add(TextBox(box, detScore = score))
        }
        val t2 = System.nanoTime()
        for ((i, crop) in crops.withIndex()) {
            val (text, score) = recognizer.read(crop, timing)
            kept[i].text = text
            kept[i].score = score
            crop.release()
        }
        val t3 = System.nanoTime()
        val lines = readingOrder(kept)
        timing["det_ms"] = ms(t0, t1)
        timing["crop_ms"] = ms(t1, t2)
        timing["rec_ms"] = ms(t2, t3)
        timing["total_ms"] = ms(t0, System.nanoTime())
        return OcrResult(kept, lines, timing, detInput)
    }
}
