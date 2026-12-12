package com.indianmirage.bench

import ai.onnxruntime.OrtEnvironment
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.indianmirage.bench.ocr.Detector
import com.indianmirage.bench.ocr.ModelInfo
import com.indianmirage.bench.ocr.OcrPipeline
import com.indianmirage.bench.ocr.OcrResult
import com.indianmirage.bench.ocr.Recognizer
import com.indianmirage.bench.ocr.RunOptions
import com.indianmirage.bench.ocr.TextBox
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.concurrent.thread
import kotlin.math.max
import kotlin.math.min

/**
 * Phase 3 benchmark screen: pick a photo, choose detector / size / model files / threads /
 * engine, run the whole pipeline on the phone and see per-stage times, boxes and text.
 * "Copy report" puts everything on the clipboard to paste into chat.
 *
 * "Test set" runs every photo in Android/data/com.indianmirage.bench/files/testset/ once
 * (after one warm-up run) and writes files/results/<settings>.jsonl: one line per photo in
 * the same format as scripts/eval_pipeline.py --save-json, so the phone can be scored and
 * compared with Python (scripts/score_phone_results.py).
 */
class MainActivity : AppCompatActivity() {

    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private var photo: Mat? = null
    private var photoName = ""
    private var decodeMs = 0.0
    private var pipeline: OcrPipeline? = null
    private var pipelineKey = ""
    private var loadMs = 0.0
    private var report = ""

    private lateinit var detSpinner: Spinner
    private lateinit var sideSpinner: Spinner
    private lateinit var precisionSpinner: Spinner
    private lateinit var recPrecisionSpinner: Spinner
    private lateinit var threadSpinner: Spinner
    private lateinit var engineSpinner: Spinner
    private lateinit var repeatSpinner: Spinner
    private lateinit var minWidthSpinner: Spinner
    private lateinit var pickButton: Button
    private lateinit var runButton: Button
    private lateinit var copyButton: Button
    private lateinit var batchButton: Button
    private lateinit var imageView: ImageView
    private lateinit var reportView: TextView
    private lateinit var textView: TextView

    private val detectors = listOf("v6_small_det" to "PP-OCRv6 small", "v6_tiny_det" to "PP-OCRv6 tiny")
    private val sides = listOf(1280, 960, 736, 640)
    private val precisions = listOf("" to "float32", "_w8" to "int8 weights", "_q8" to "int8 static (QDQ)")
    private val threadChoices = listOf(0, 1, 2, 4, 8)
    private val engines = listOf("CPU", "XNNPACK", "NNAPI")
    private val repeatChoices = listOf(5, 10, 20, 0)
    private val minWidths = listOf(320, 160)

    private val picker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) loadPhoto(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        detSpinner = findViewById(R.id.detSpinner)
        sideSpinner = findViewById(R.id.sideSpinner)
        precisionSpinner = findViewById(R.id.precisionSpinner)
        recPrecisionSpinner = findViewById(R.id.recPrecisionSpinner)
        threadSpinner = findViewById(R.id.threadSpinner)
        engineSpinner = findViewById(R.id.engineSpinner)
        repeatSpinner = findViewById(R.id.repeatSpinner)
        minWidthSpinner = findViewById(R.id.minWidthSpinner)
        pickButton = findViewById(R.id.pickButton)
        runButton = findViewById(R.id.runButton)
        copyButton = findViewById(R.id.copyButton)
        batchButton = findViewById(R.id.batchButton)
        imageView = findViewById(R.id.imageView)
        reportView = findViewById(R.id.reportView)
        textView = findViewById(R.id.textView)

        detSpinner.fill(detectors.map { it.second })
        sideSpinner.fill(sides.map { "$it px" })
        precisionSpinner.fill(precisions.map { it.second })
        recPrecisionSpinner.fill(precisions.map { it.second })
        threadSpinner.fill(threadChoices.map { if (it == 0) "auto" else "$it" })
        engineSpinner.fill(engines)
        repeatSpinner.fill(repeatChoices.map { if (it == 0) "first run only" else "$it runs (median)" })
        minWidthSpinner.fill(minWidths.map { if (it == 320) "320 px (PaddleX)" else "$it px" })

        if (!OpenCVLoader.initLocal()) {
            reportView.text = "OpenCV could not be loaded"
            runButton.isEnabled = false
        }
        pickButton.setOnClickListener { picker.launch("image/*") }
        runButton.setOnClickListener { runBenchmark() }
        copyButton.setOnClickListener { copyReport() }
        batchButton.setOnClickListener { runTestSet() }
        getExternalFilesDir("testset")  // creates the folder so it can be filled over USB
        getExternalFilesDir("results")
        reportView.text = "1. Photo chuno  2. Settings  3. Run\n" +
            "Ya photos ko Android/data/$packageName/files/testset/ mein daal ke 'Run test set' dabao."
    }

    private fun Spinner.fill(items: List<String>) {
        adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, items)
        setSelection(0)
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_LONG).show()

    private fun setBusy(busy: Boolean) {
        pickButton.isEnabled = !busy
        runButton.isEnabled = !busy
        copyButton.isEnabled = !busy
        batchButton.isEnabled = !busy
    }

    private fun loadPhoto(uri: Uri) {
        setBusy(true)
        thread {
            val file = File(cacheDir, "photo")
            try {
                contentResolver.openInputStream(uri)?.use { input -> file.outputStream().use { input.copyTo(it) } }
                val t0 = System.nanoTime()
                val img = Imgcodecs.imread(file.absolutePath, Imgcodecs.IMREAD_COLOR)
                val ms = (System.nanoTime() - t0) / 1e6
                if (img.empty()) {
                    runOnUiThread { toast("Ye photo nahi khuli (JPEG/PNG chuno)"); setBusy(false) }
                    return@thread
                }
                val bmp = preview(img, emptyList())
                runOnUiThread {
                    photo?.release()
                    photo = img
                    photoName = uri.lastPathSegment ?: "photo"
                    decodeMs = ms
                    imageView.setImageBitmap(bmp)
                    textView.text = ""
                    reportView.text = String.format(Locale.US, "Photo: %d x %d px, decode %.0f ms. Ab Run dabao.",
                        img.cols(), img.rows(), ms)
                    setBusy(false)
                }
            } catch (e: Exception) {
                runOnUiThread { toast("Photo error: ${e.message}"); setBusy(false) }
            }
        }
    }

    /** Photo shrunk to a 1280 px long side with the detected boxes drawn in red. */
    private fun preview(img: Mat, boxes: List<TextBox>): Bitmap {
        val scale = min(1.0, 1280.0 / max(img.cols(), img.rows()))
        val small = Mat()
        Imgproc.resize(img, small, Size(img.cols() * scale, img.rows() * scale), 0.0, 0.0, Imgproc.INTER_AREA)
        val polys = boxes.map { b -> MatOfPoint(*b.box.map { Point(it[0] * scale, it[1] * scale) }.toTypedArray()) }
        if (polys.isNotEmpty()) Imgproc.polylines(small, polys, true, Scalar(0.0, 0.0, 255.0), 3)
        val rgba = Mat()
        Imgproc.cvtColor(small, rgba, Imgproc.COLOR_BGR2RGBA)
        val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        small.release(); rgba.release(); polys.forEach { it.release() }
        return bmp
    }

    private fun asset(name: String): ByteArray = assets.open("models/$name").use { it.readBytes() }

    /** (Re)load the two ONNX sessions when the model files, threads or engine change. */
    private fun ensurePipeline(det: String, detPrecision: String, recPrecision: String, run: RunOptions) {
        val key = "$det$detPrecision|$recPrecision|${run.threads}|${run.provider}"
        if (key == pipelineKey && pipeline != null) return
        pipeline?.let { it.detector.close(); it.recognizer.close() }
        pipeline = null
        val t0 = System.nanoTime()
        val detName = "$det$detPrecision"
        val recName = "track_a_rec$recPrecision"
        val detector = Detector(env, asset("$detName.onnx"), ModelInfo(String(asset("$detName.json"))), run)
        val recognizer = Recognizer(env, asset("$recName.onnx"), ModelInfo(String(asset("$recName.json"))), run)
        loadMs = (System.nanoTime() - t0) / 1e6
        pipeline = OcrPipeline(detector, recognizer)
        pipelineKey = key
    }

    private fun runBenchmark() {
        val img = photo ?: run { toast("Pehle photo chuno"); return }
        val det = detectors[detSpinner.selectedItemPosition]
        val side = sides[sideSpinner.selectedItemPosition]
        val precision = precisions[precisionSpinner.selectedItemPosition]
        val recPrecision = precisions[recPrecisionSpinner.selectedItemPosition]
        val runOpts = RunOptions(threadChoices[threadSpinner.selectedItemPosition], engines[engineSpinner.selectedItemPosition])
        val repeats = repeatChoices[repeatSpinner.selectedItemPosition]
        val minW = minWidths[minWidthSpinner.selectedItemPosition]
        setBusy(true)
        reportView.text = "Chal raha hai..."
        thread {
            try {
                ensurePipeline(det.first, precision.first, recPrecision.first, runOpts)
                val p = pipeline!!
                p.recognizer.minWidth = minW
                val first = p.run(img, side)
                val timed = (0 until repeats).map { p.run(img, side) }
                val bmp = preview(img, first.boxes)
                val text = buildReport(det.second, precision.second, recPrecision.second, side, runOpts, repeats, first, timed)
                runOnUiThread {
                    report = text + "\n\nText:\n" + first.lines.joinToString("\n")
                    reportView.text = text
                    textView.text = first.lines.joinToString("\n")
                    imageView.setImageBitmap(bmp)
                    setBusy(false)
                }
            } catch (e: Throwable) {
                runOnUiThread {
                    reportView.text = "Error: ${e.javaClass.simpleName}: ${e.message}"
                    setBusy(false)
                }
            }
        }
    }

    /** Battery temperature in °C (a rough sign of the phone heating up and slowing down). */
    private fun batteryTempC(): Double {
        val i = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return Double.NaN
        val t = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
        return if (t == Int.MIN_VALUE) Double.NaN else t / 10.0
    }

    private fun finite(v: Double) = if (v.isFinite()) v else 0.0

    /** One photo's result in the scripts/eval_pipeline.py --save-json format (plus size and decode time). */
    private fun resultJson(name: String, img: Mat, r: OcrResult, decode: Double): JSONObject {
        val boxes = JSONArray()
        for (b in r.boxes) {
            val pts = JSONArray()
            for (pt in b.box) pts.put(JSONArray().put(pt[0]).put(pt[1]))
            boxes.put(JSONObject().put("box", pts).put("text", b.text)
                .put("score", finite(b.score.toDouble())).put("det_score", finite(b.detScore)))
        }
        val timing = JSONObject()
        timing.put("decode_ms", Math.round(decode * 10) / 10.0)
        for ((k, v) in r.timingMs) timing.put(k, Math.round(v * 10) / 10.0)
        return JSONObject().put("file", name).put("width", img.cols()).put("height", img.rows())
            .put("det_input", JSONArray().put(r.detInput[0]).put(r.detInput[1]))
            .put("boxes", boxes).put("lines", JSONArray(r.lines)).put("text", r.lines.joinToString(" "))
            .put("timing_ms", timing)
    }

    private fun percentile(values: List<Double>, q: Double): Double {
        if (values.isEmpty()) return 0.0
        val s = values.sorted()
        val i = kotlin.math.ceil(q * s.size).toInt() - 1
        return s[i.coerceIn(0, s.size - 1)]
    }

    private fun runTestSet() {
        val dir = getExternalFilesDir("testset")
        val files = dir?.listFiles { f ->
            val n = f.name.lowercase(Locale.US)
            f.isFile && (n.endsWith(".jpg") || n.endsWith(".jpeg") || n.endsWith(".png"))
        }?.sortedBy { it.name } ?: emptyList()
        if (files.isEmpty()) {
            reportView.text = "Folder khaali hai: Android/data/$packageName/files/testset/\n" +
                "Laptop se USB pe photos daalo (adb push ya Android Studio Device Explorer)."
            return
        }
        val det = detectors[detSpinner.selectedItemPosition]
        val side = sides[sideSpinner.selectedItemPosition]
        val precision = precisions[precisionSpinner.selectedItemPosition]
        val recPrecision = precisions[recPrecisionSpinner.selectedItemPosition]
        val runOpts = RunOptions(threadChoices[threadSpinner.selectedItemPosition], engines[engineSpinner.selectedItemPosition])
        val minW = minWidths[minWidthSpinner.selectedItemPosition]
        val threadsTag = if (runOpts.threads == 0) "auto" else "${runOpts.threads}"
        val recTag = if (recPrecision.first == precision.first) "" else "_rec" + recPrecision.first.ifEmpty { "_f32" }.removePrefix("_")
        val tag = "${det.first}_${side}${precision.first}${recTag}_t${threadsTag}_${runOpts.provider.lowercase(Locale.US)}" +
            (if (minW != 320) "_mw$minW" else "")
        setBusy(true)
        reportView.text = "Test set: model load..."
        thread {
            try {
                ensurePipeline(det.first, precision.first, recPrecision.first, runOpts)
                val p = pipeline!!
                p.recognizer.minWidth = minW
                val tempStart = batteryTempC()
                val warm = Imgcodecs.imread(files[0].absolutePath, Imgcodecs.IMREAD_COLOR)
                if (!warm.empty()) p.run(warm, side)
                warm.release()
                val keys = listOf("decode_ms", "det_ms", "det_model_ms", "crop_ms", "rec_ms", "rec_model_ms", "total_ms")
                val stage = keys.associateWith { ArrayList<Double>() }
                val boxCounts = ArrayList<Double>()
                val charCounts = ArrayList<Double>()
                var failed = 0
                val outFile = File(getExternalFilesDir("results"), "$tag.jsonl")
                val wall0 = System.nanoTime()
                outFile.bufferedWriter(Charsets.UTF_8).use { w ->
                    for ((i, f) in files.withIndex()) {
                        val t0 = System.nanoTime()
                        val img = Imgcodecs.imread(f.absolutePath, Imgcodecs.IMREAD_COLOR)
                        val decode = (System.nanoTime() - t0) / 1e6
                        if (img.empty()) { failed++; img.release(); continue }
                        val r = p.run(img, side)
                        w.write(resultJson(f.name, img, r, decode).toString())
                        w.write("\n")
                        img.release()
                        stage.getValue("decode_ms").add(decode)
                        for (k in keys.drop(1)) stage.getValue(k).add(r.timingMs[k] ?: 0.0)
                        boxCounts.add(r.boxes.size.toDouble())
                        charCounts.add(r.boxes.sumOf { it.text.length }.toDouble())
                        val total = r.timingMs["total_ms"] ?: 0.0
                        runOnUiThread { reportView.text = "Test set: ${i + 1}/${files.size}  ${f.name}  ${fmt(total)} ms" }
                    }
                }
                val wallS = (System.nanoTime() - wall0) / 1e9
                val tempEnd = batteryTempC()
                val totals = stage.getValue("total_ms")
                val half = totals.size / 2
                val recModelSum = stage.getValue("rec_model_ms").sum()
                val charSum = charCounts.sum()
                val soc = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else Build.HARDWARE
                val sb = StringBuilder()
                sb.append("Indian Mirage test-set run\n")
                sb.append("Device: ${Build.MANUFACTURER} ${Build.MODEL}, SoC $soc, Android ${Build.VERSION.RELEASE}\n")
                sb.append("Settings: ${det.second}, ${precision.second}, $side px; recognizer ${recPrecision.second}, " +
                    "min width $minW px; engine ${runOpts.provider}, threads $threadsTag\n")
                sb.append("Photos: ${totals.size} (failed $failed), wall time ${fmt(wallS)} s, model load ${fmt(loadMs)} ms\n")
                sb.append(String.format(Locale.US, "Battery: %.1f -> %.1f C\n", tempStart, tempEnd))
                sb.append("Per photo (ms):      median      p90      max\n")
                for (k in keys) {
                    val v = stage.getValue(k)
                    sb.append(String.format(Locale.US, "  %-12s %9.1f %8.1f %8.1f\n", k.removeSuffix("_ms"),
                        median(v), percentile(v, 0.9), v.maxOrNull() ?: 0.0))
                }
                sb.append(String.format(Locale.US, "Median total, first half vs second half: %.1f vs %.1f ms\n",
                    median(totals.subList(0, half)), median(totals.subList(half, totals.size))))
                sb.append(String.format(Locale.US, "Boxes per photo: median %.0f; characters per photo: median %.0f\n",
                    median(boxCounts), median(charCounts)))
                sb.append(String.format(Locale.US, "Recognizer model time per 100 characters: %.1f ms\n",
                    if (charSum > 0) recModelSum / charSum * 100 else 0.0))
                sb.append("Results: Android/data/$packageName/files/results/$tag.jsonl")
                val text = sb.toString()
                File(getExternalFilesDir("results"), "${tag}_summary.txt").writeText(text + "\n", Charsets.UTF_8)
                runOnUiThread {
                    report = text
                    reportView.text = text
                    textView.text = ""
                    setBusy(false)
                }
            } catch (e: Throwable) {
                runOnUiThread {
                    reportView.text = "Error: ${e.javaClass.simpleName}: ${e.message}"
                    setBusy(false)
                }
            }
        }
    }

    private fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val s = values.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2
    }

    private fun buildReport(det: String, precision: String, recPrecision: String, side: Int, run: RunOptions, repeats: Int,
                            first: OcrResult, timed: List<OcrResult>): String {
        val mi = Debug.MemoryInfo()
        Debug.getMemoryInfo(mi)
        val soc = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else Build.HARDWARE
        val img = photo!!
        val sb = StringBuilder()
        sb.append("Indian Mirage benchmark\n")
        sb.append("Device: ${Build.MANUFACTURER} ${Build.MODEL}, SoC $soc, Android ${Build.VERSION.RELEASE}, " +
            "${Runtime.getRuntime().availableProcessors()} cores\n")
        sb.append("Photo: ${img.cols()} x ${img.rows()} px (decode ${fmt(decodeMs)} ms)\n")
        sb.append("Detector: $det, $precision, ${side} px -> input ${first.detInput[1]} x ${first.detInput[0]}\n")
        sb.append("Recognizer: Track A, $recPrecision, min width ${pipeline?.recognizer?.minWidth ?: 320} px\n")
        sb.append("Engine: ${run.provider}, threads ${if (run.threads == 0) "auto" else run.threads}\n")
        sb.append("Model load: ${fmt(loadMs)} ms; boxes ${first.boxes.size}, lines ${first.lines.size}\n")
        sb.append("First run total: ${fmt(first.timingMs["total_ms"] ?: 0.0)} ms\n")
        if (timed.isNotEmpty()) {
            sb.append("Median of ${timed.size} runs (ms):\n")
            val keys = listOf("det_pre_ms", "det_model_ms", "det_post_ms", "crop_ms",
                "rec_pre_ms", "rec_model_ms", "rec_post_ms", "det_ms", "rec_ms", "total_ms")
            for (k in keys) {
                val v = median(timed.map { it.timingMs[k] ?: 0.0 })
                sb.append(String.format(Locale.US, "  %-13s %8.1f\n", k.removeSuffix("_ms"), v))
            }
        }
        sb.append("Memory (PSS): ${fmt(mi.totalPss / 1024.0)} MB")
        return sb.toString()
    }

    private fun fmt(v: Double) = String.format(Locale.US, "%.0f", v)

    private fun copyReport() {
        if (report.isEmpty()) { toast("Pehle Run karo"); return }
        val cm = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("Indian Mirage report", report))
        toast("Report copy ho gayi")
    }

    override fun onDestroy() {
        pipeline?.let { it.detector.close(); it.recognizer.close() }
        photo?.release()
        super.onDestroy()
    }
}
