package io.github.amruthwo.Clamor

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import java.io.File

/**
 * Keeps Clamor in the swarm while the app is in the background: a foreground service with a
 * notification (clamor-node itself runs inside the app's process). Also:
 *  - lets mDNS (finding the swarm on Wi-Fi) through: Android drops multicast without a lock;
 *  - keeps the CPU awake only while the phone charges, so it can help the swarm overnight
 *    without draining the battery;
 *  - tells clamor-node the battery state (power.txt): apps may not read the kernel's battery
 *    files on Android, and Clamor pauses a phone that is on battery unless told otherwise.
 */
class ClamorService : Service() {
  private var multicast: WifiManager.MulticastLock? = null
  private var wake: PowerManager.WakeLock? = null
  /** While clamor-node starts or runs part of a model (busy.txt): Wi-Fi at full speed. */
  private var wifiLock: WifiManager.WifiLock? = null
  /** While a part is starting (downloading, loading): the phone stays awake, even on battery,
   *  so a download with the screen off does not stall. Released as soon as it has started. */
  private var busyWake: PowerManager.WakeLock? = null
  private val handler = Handler(Looper.getMainLooper())
  private val checkBusy = object : Runnable {
    override fun run() {
      val (starting, running) = try {
        val f = File(applicationInfo.dataDir, BUSY_FILE).readText().trim().split(" ")
        Pair(f.getOrNull(0) == "1", f.getOrNull(1) == "1")
      } catch (_: Exception) { Pair(false, false) }
      setBusy(starting, running)
      handler.postDelayed(this, 3000)
    }
  }

  private fun setBusy(starting: Boolean, running: Boolean) {
    if (starting || running) {
      if (wifiLock?.isHeld != true) {
        val wifi = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        // Low latency (Android 10+) applies while the screen is on; high performance covers older
        // phones. With the screen off, the wake lock below keeps a download going.
        @Suppress("DEPRECATION")
        val mode = if (Build.VERSION.SDK_INT >= 29) WifiManager.WIFI_MODE_FULL_LOW_LATENCY else WifiManager.WIFI_MODE_FULL_HIGH_PERF
        wifiLock = wifi.createWifiLock(mode, "clamor:busy").apply { setReferenceCounted(false); acquire() }
      }
    } else {
      wifiLock?.let { if (it.isHeld) it.release() }
      wifiLock = null
    }
    if (starting) {
      if (busyWake?.isHeld != true) {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        // At most an hour per hold: a stuck start must not drain the battery.
        busyWake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "clamor:starting").apply { setReferenceCounted(false); acquire(60 * 60 * 1000L) }
      }
    } else {
      busyWake?.let { if (it.isHeld) it.release() }
      busyWake = null
    }
  }

  private val battery = object : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
      val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
      val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
      val plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
      val pct = if (level >= 0 && scale > 0) level * 100 / scale else 0
      try {
        // The app's data folder, where clamor-node looks (Tauri's app_data_dir on Android is the
        // data folder itself: PathPlugin.getDataDir, no app id appended, whatever its doc says).
        // Writing to dataDir/<app id> instead meant no battery for ever ("This device has no
        // battery"), and a phone set to pause on battery never paused.
        File(applicationInfo.dataDir, POWER_FILE).writeText("$pct ${if (plugged) 1 else 0}\n")
      } catch (_: Exception) {}
      if (plugged) holdWake() else releaseWake()
    }
  }

  override fun onCreate() {
    super.onCreate()
    val nm = getSystemService(NotificationManager::class.java)
    nm.createNotificationChannel(NotificationChannel(CHANNEL, "Clamor in the background", NotificationManager.IMPORTANCE_LOW).apply {
      description = "Shown while Clamor keeps this device in your swarm"
    })
    val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
    val n: Notification = Notification.Builder(this, CHANNEL)
      .setContentTitle("Clamor")
      .setContentText("Part of your swarm. It helps only while charging, unless you change that.")
      .setSmallIcon(R.mipmap.ic_launcher)
      .setContentIntent(open)
      .setOngoing(true)
      .build()
    if (Build.VERSION.SDK_INT >= 34) {
      startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
    } else {
      startForeground(1, n)
    }
    val wifi = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
    multicast = wifi.createMulticastLock("clamor-mdns").apply { setReferenceCounted(false); acquire() }
    // The current state arrives at once (the battery broadcast is sticky), then on every change.
    registerReceiver(battery, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    handler.post(checkBusy)
  }

  private fun holdWake() {
    if (wake?.isHeld == true) return
    val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
    wake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "clamor:charging").apply { setReferenceCounted(false); acquire() }
  }

  private fun releaseWake() {
    wake?.let { if (it.isHeld) it.release() }
    wake = null
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int = START_STICKY

  override fun onDestroy() {
    try { unregisterReceiver(battery) } catch (_: Exception) {}
    multicast?.let { if (it.isHeld) it.release() }
    handler.removeCallbacks(checkBusy)
    setBusy(false, false)
    releaseWake()
    super.onDestroy()
  }

  override fun onBind(intent: Intent?): IBinder? = null

  companion object {
    const val CHANNEL = "clamor"
    /** Battery state for clamor-node: "<percent> <1 if plugged in>" (read by probe::read_power). */
    const val POWER_FILE = "power.txt"
    /** What clamor-node is doing: "<starting 0/1> <running 0/1>" (written by member.rs Slot). */
    const val BUSY_FILE = "busy.txt"
  }
}
