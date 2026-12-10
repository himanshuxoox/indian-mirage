package com.indianmirage.bench

import ai.onnxruntime.OrtEnvironment
import android.content.ClipData
import android.content.ClipboardManager
import android.graphics.Bitmap
import android.net.Uri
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
import java.io.File
import java.util.Locale
import kotlin.concurrent.thread
import kotlin.math.max
import kotlin.math.min

/**
 * Phase 3 benchmark screen: pick a photo, choose detector / size / model files / threads /
 * engine, run the whole pipeline on the phone and see per-stage times, boxes and text.
 * "Copy report" puts everything on the clipboard to paste into chat.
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
    private lateinit var threadSpinner: Spinner
    private lateinit var engineSpinner: Spinner
    private lateinit var repeatSpinner: Spinner
    private lateinit var pickButton: Button
    private lateinit var runButton: Button
    private lateinit var copyButton: Button
    private lateinit var imageView: ImageView
    private lateinit var reportView: TextView
    private lateinit var textView: TextView

    private val detectors = listOf("v6_small_det" to "PP-OCRv6 small", "v6_tiny_det" to "PP-OCRv6 tiny")
    private val sides = listOf(1280, 960, 736, 640)
    private val precisions = listOf("" to "float32", "_w8" to "int8 weights")
    private val threadChoices = listOf(0, 1, 2, 4, 8)
    private val engines = listOf("CPU", "XNNPACK", "NNAPI")
    private val repeatChoices = listOf(5, 10, 20, 0)

    private val picker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) loadPhoto(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        detSpinner = findViewById(R.id.detSpinner)
        sideSpinner = findViewById(R.id.sideSpinner)
        precisionSpinner = findViewById(R.id.precisionSpinner)
        threadSpinner = findViewById(R.id.threadSpinner)
        engineSpinner = findViewById(R.id.engineSpinner)
        repeatSpinner = findViewById(R.id.repeatSpinner)
        pickButton = findViewById(R.id.pickButton)
        runButton = findViewById(R.id.runButton)
        copyButton = findViewById(R.id.copyButton)
        imageView = findViewById(R.id.imageView)
        reportView = findViewById(R.id.reportView)
        textView = findViewById(R.id.textView)

        detSpinner.fill(detectors.map { it.second })
        sideSpinner.fill(sides.map { "$it px" })
        precisionSpinner.fill(precisions.map { it.second })
        threadSpinner.fill(threadChoices.map { if (it == 0) "auto" else "$it" })
        engineSpinner.fill(engines)
        repeatSpinner.fill(repeatChoices.map { if (it == 0) "first run only" else "$it runs (median)" })

        if (!OpenCVLoader.initLocal()) {
            reportView.text = "OpenCV could not be loaded"
            runButton.isEnabled = false
        }
        pickButton.setOnClickListener { picker.launch("image/*") }
        runButton.setOnClickListener { runBenchmark() }
        copyButton.setOnClickListener { copyReport() }
        reportView.text = "1. Photo chuno  2. Settings  3. Run"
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
    private fun ensurePipeline(det: String, precision: String, run: RunOptions) {
        val key = "$det$precision|${run.threads}|${run.provider}"
        if (key == pipelineKey && pipeline != null) return
        pipeline?.let { it.detector.close(); it.recognizer.close() }
        pipeline = null
        val t0 = System.nanoTime()
        val detName = "$det$precision"
        val recName = "track_a_rec$precision"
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
        val runOpts = RunOptions(threadChoices[threadSpinner.selectedItemPosition], engines[engineSpinner.selectedItemPosition])
        val repeats = repeatChoices[repeatSpinner.selectedItemPosition]
        setBusy(true)
        reportView.text = "Chal raha hai..."
        thread {
            try {
                ensurePipeline(det.first, precision.first, runOpts)
                val p = pipeline!!
                val first = p.run(img, side)
                val timed = (0 until repeats).map { p.run(img, side) }
                val bmp = preview(img, first.boxes)
                val text = buildReport(det.second, precision.second, side, runOpts, repeats, first, timed)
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

    private fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val s = values.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2
    }

    private fun buildReport(det: String, precision: String, side: Int, run: RunOptions, repeats: Int,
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
        sb.append("Recognizer: Track A, $precision\n")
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
