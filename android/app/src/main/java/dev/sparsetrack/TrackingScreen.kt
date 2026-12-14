package dev.sparsetrack

import android.graphics.Bitmap
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale

internal enum class Mode { LOADING, READY, RUNNING, PAUSED, DONE, ERROR }
internal data class TrackUi(
    val mode: Mode = Mode.LOADING, val frame: Bitmap? = null, val mask: Bitmap? = null,
    val index: Int = 0, val total: Int = 0, val ms: Double = 0.0, val fps: Double = 0.0,
    val point: Offset? = null, val error: String = ""
)

private val mint = Color(0xFF6CE2BC)
private val theme = darkColorScheme(primary = mint, background = Color(0xFF101720),
    onPrimary = Color(0xFF102621), secondaryContainer = Color(0xFF24303E),
    onSecondaryContainer = Color(0xFFE3EDF5))

@Composable
internal fun TrackingScreen(ui: TrackUi, track: (Float, Float) -> Unit, reset: () -> Unit,
                            pause: () -> Unit, pick: () -> Unit, record: () -> Unit) {
    MaterialTheme(colorScheme = theme) {
        Surface(color = theme.background, modifier = Modifier.fillMaxSize()) {
            Column(Modifier.safeDrawingPadding().padding(horizontal = 18.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("SparseTrack", fontSize = 26.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
                    Text("QNN  /  HTP", color = mint, fontSize = 12.sp)
                }
                Text(when (ui.mode) {
                    Mode.LOADING -> "正在读取首帧…"
                    Mode.READY -> "点击画面中的目标，开始跟踪"
                    Mode.RUNNING -> if (ui.index == 0) "正在初始化跟踪…" else "正在跟踪"
                    Mode.PAUSED -> "已暂停"
                    Mode.DONE -> "跟踪完成"
                    Mode.ERROR -> ui.error
                }, color = if (ui.mode == Mode.ERROR) theme.error else mint, maxLines = 2)
                Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                    ui.frame?.let { frame ->
                        // 点击区域严格等于视频显示区域，遮罩和视频使用同一个边界。
                        Box(Modifier.aspectRatio(frame.width.toFloat() / frame.height)
                            .clip(RoundedCornerShape(12.dp))
                            .pointerInput(ui.mode) {
                                if (ui.mode == Mode.READY) detectTapGestures { p ->
                                    track((p.x / size.width).coerceIn(0f, 1f), (p.y / size.height).coerceIn(0f, 1f))
                                }
                            }) {
                            Image(frame.asImageBitmap(), "视频画面", Modifier.matchParentSize(), contentScale = ContentScale.FillBounds)
                            ui.mask?.let { Image(it.asImageBitmap(), null, Modifier.matchParentSize(), contentScale = ContentScale.FillBounds) }
                            ui.point?.let { p ->
                                Canvas(Modifier.matchParentSize()) {
                                    drawCircle(mint, 12.dp.toPx(), Offset(p.x*size.width,p.y*size.height), style = Stroke(3.dp.toPx()))
                                }
                            }
                        }
                    }
                    if (ui.mode == Mode.LOADING) CircularProgressIndicator()
                }
                LinearProgressIndicator(progress = { ui.index.toFloat() / ui.total.coerceAtLeast(1) },
                    modifier = Modifier.fillMaxWidth())
                Text(if (ui.index > 0) String.format(Locale.US,"%d / %d    ·    %.1f FPS    ·    HTP %.1f ms",
                    ui.index,ui.total,ui.fps,ui.ms) else ui.frame?.let { "${it.width} × ${it.height}    /    ${ui.total} 帧" } ?: "",
                    color = Color(0xffb2c2d1), fontSize = 14.sp)
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    FilledTonalButton(pause, Modifier.weight(1f), enabled = ui.mode == Mode.RUNNING || ui.mode == Mode.PAUSED) {
                        Text(if (ui.mode == Mode.PAUSED) "继续" else "暂停")
                    }
                    FilledTonalButton(reset, Modifier.weight(1f), enabled = ui.frame != null && ui.mode != Mode.READY) { Text("重新选点") }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Button(record, Modifier.weight(1f).height(50.dp)) { Text("拍摄视频") }
                    OutlinedButton(pick, Modifier.weight(1f).height(50.dp)) { Text("导入 MP4") }
                }
            }
        }
    }
}
