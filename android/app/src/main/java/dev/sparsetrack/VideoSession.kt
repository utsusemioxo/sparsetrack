package dev.sparsetrack

import android.content.Context
import android.graphics.*
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.util.Log
import java.io.File

internal data class Prediction(val image: Bitmap, val mask: Bitmap, val ms: Double)

internal class VideoSession(private val context: Context) {
    private var decoder: MediaMetadataRetriever? = null
    private val frames = ArrayDeque<Bitmap>()
    private var session = 0L
    private val colors = IntArray(128 * 128)
    private val scaled = Bitmap.createBitmap(512, 512, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(scaled)
    private val filter = Paint(Paint.FILTER_BITMAP_FLAG)
    private val target = Rect(0, 0, 512, 512)

    private fun extract(name: String): File {
        val file = File(context.filesDir, name)
        val tmp = File.createTempFile("asset", ".tmp", context.filesDir)
        try {
            context.assets.open(name).use { input -> tmp.outputStream().use { input.copyTo(it) } }
            check(tmp.renameTo(file)) { "无法加载 $name" }
        } finally { tmp.delete() }
        return file
    }

    fun open(uri: Uri?): Pair<Bitmap, Int> {
        frames.clear()
        decoder?.release()
        val reader = MediaMetadataRetriever()
        decoder = reader
        if (uri == null) reader.setDataSource(extract("demo.mp4").absolutePath)
        else reader.setDataSource(context, uri)
        val count = reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)
            ?.toIntOrNull() ?: 0
        require(count > 0) { "视频不支持逐帧读取，请换一个 MP4" }
        return checkNotNull(reader.getFrameAtIndex(0)) { "无法解码首帧" } to count
    }

    fun start(x: Float, y: Float) {
        frames.clear()
        if (session == 0L) {
            System.loadLibrary("tracker_jni")
            listOf("image_encoder.bin", "memory_attention.bin", "memory_encoder.bin",
                "mask_decoder.bin", "params").forEach { extract(it) }
            session = MainActivity.create(context.filesDir.absolutePath, context.applicationInfo.nativeLibraryDir)
        }
        MainActivity.start(session, x, y)
    }

    fun next(i: Int, first: Bitmap, count: Int): Prediction {
        // 高分辨率拍摄视频按帧大小限制预取量。
        if (i > 0 && frames.isEmpty()) {
            val batch = (32_000_000 / first.byteCount).coerceIn(1, 12)
            frames.addAll(checkNotNull(decoder).getFramesAtIndex(i, minOf(batch, count - i)))
        }
        val frame = if (i == 0) first else frames.removeFirst()
        canvas.drawBitmap(frame, null, target, filter)
        val ms = MainActivity.process(session, scaled, colors)
        if (i == 0 || i == count - 1) Log.i("SparseTrack", "Frame $i HTP $ms ms mask ${colors.count { it != 0 }}")
        return Prediction(frame, Bitmap.createBitmap(colors, 128, 128, Bitmap.Config.ARGB_8888), ms)
    }

    fun close() {
        if (session != 0L) MainActivity.destroy(session)
        decoder?.release()
    }
}
