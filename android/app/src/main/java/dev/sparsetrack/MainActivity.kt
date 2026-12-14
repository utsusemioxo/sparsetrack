package dev.sparsetrack

import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.*
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import java.io.File
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    // 保留已有 JNI 符号，所有调用和释放都在同一个工作线程上串行执行。
    companion object {
        @JvmStatic external fun create(dir: String, libs: String): Long
        @JvmStatic external fun destroy(session: Long)
        @JvmStatic external fun start(session: Long, x: Float, y: Float)
        @JvmStatic external fun process(session: Long, image: Bitmap, mask: IntArray): Double
    }

    private val thread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private val video by lazy { VideoSession(applicationContext) }
    private var task: Job? = null
    private var first: Bitmap? = null
    private var source: Uri? = null
    private var capture: File? = null
    private val paused = MutableStateFlow(false)
    private var ui by mutableStateOf(TrackUi())

    private val pick = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) open(uri)
    }
    private val record = registerForActivityResult(ActivityResultContracts.CaptureVideo()) { ok ->
        val file = capture
        capture = null
        if (ok && file != null && file.length() > 0) {
            val saved = File(file.parentFile, "last.mp4")
            if (file.renameTo(saved)) open(Uri.fromFile(saved)) else open(Uri.fromFile(file))
        } else {
            file?.delete()
            if (ok) message("相机未返回有效视频")
        }
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        capture = state?.getString("pending")?.let(::File)
        setContent {
            TrackingScreen(ui, ::track, ::reset, { pause(!paused.value) },
                { launchSource { pick.launch(arrayOf("video/mp4")) } },
                { launchSource {
                    val dir = File(filesDir, "recordings").apply { mkdirs() }
                    val file = File.createTempFile("clip-", ".mp4", dir)
                    capture = file
                    record.launch(FileProvider.getUriForFile(this, "$packageName.recordings", file))
                } })
        }
        open(state?.getString("source")?.let(Uri::parse))
    }

    private fun launchSource(action: () -> Unit) {
        pause(true)
        try { action() } catch (e: Exception) {
            capture?.delete()
            capture = null
            message("无法打开相机或文件选择器")
        }
    }

    private fun message(text: String) {
        android.widget.Toast.makeText(this, text, android.widget.Toast.LENGTH_LONG).show()
    }

    private fun runTask(block: suspend () -> Unit) {
        task?.cancel()
        task = lifecycleScope.launch {
            try { block() }
            catch (e: CancellationException) { throw e }
            catch (e: Throwable) {
                Log.e("SparseTrack", "Video failed", e)
                ui = ui.copy(mode = Mode.ERROR, error = e.message ?: "视频处理失败")
            }
        }
    }

    private fun open(uri: Uri?) {
        source = uri
        first = null
        ui = TrackUi()
        runTask {
            val (image, count) = withContext(thread) { video.open(uri) }
            first = image
            ui = TrackUi(mode = Mode.READY, frame = image, total = count)
        }
    }

    private fun reset() {
        task?.cancel()
        ui = TrackUi(mode = Mode.READY, frame = first, total = ui.total)
    }

    private fun track(x: Float, y: Float) {
        val initial = first ?: return
        if (ui.mode != Mode.READY) return
        val count = ui.total
        paused.value = false
        ui = ui.copy(mode = Mode.RUNNING, point = androidx.compose.ui.geometry.Offset(x, y))
        runTask {
            withContext(thread) { video.start(x, y) }
            var last = 0L
            for (i in 0 until count) {
                if (paused.value) last = 0
                paused.first { !it }
                // 每次只申请一帧推理，避免 UI 消费不及时造成排队。
                val result = withContext(thread) { video.next(i, initial, count) }
                val now = System.nanoTime()
                val fps = if (last == 0L) 0.0 else 1e9 / (now - last)
                last = now
                ui = ui.copy(frame = result.image, mask = result.mask, point = null,
                    index = i + 1, ms = result.ms,
                    fps = if (ui.fps == 0.0) fps else .85 * ui.fps + .15 * fps,
                    mode = if (i + 1 == count) Mode.DONE else ui.mode)
            }
        }
    }

    private fun pause(stop: Boolean) {
        if (ui.mode != Mode.RUNNING && ui.mode != Mode.PAUSED) return
        paused.value = stop
        ui = ui.copy(mode = if (stop) Mode.PAUSED else Mode.RUNNING)
    }

    override fun onSaveInstanceState(out: Bundle) {
        out.putString("pending", capture?.absolutePath)
        out.putString("source", source?.toString())
        super.onSaveInstanceState(out)
    }
    override fun onPause() { pause(true); super.onPause() }
    override fun onDestroy() {
        task?.cancel()
        thread.executor.execute { video.close() }
        thread.close()
        super.onDestroy()
    }
}
