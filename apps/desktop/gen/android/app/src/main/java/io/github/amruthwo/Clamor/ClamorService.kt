package io.github.amruthwo.Clamor

import android.app.ActivityManager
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
import android.net.ConnectivityManager
import android.net.Network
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
 * "Quit" in the notification closes Clamor completely, as the desktop tray's Quit does.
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
  /** Set by "Quit": the process ends once the service has stopped. */
  private var quitting = false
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
    val n = notification("Part of your swarm. It helps only while charging, unless you change that.", true)
    if (Build.VERSION.SDK_INT >= 34) {
      startForeground(NOTIFICATION_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
    } else {
      startForeground(NOTIFICATION_ID, n)
    }
    val wifi = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
    multicast = wifi.createMulticastLock("clamor-mdns").apply { setReferenceCounted(false); acquire() }
    // The current state arrives at once (the battery broadcast is sticky), then on every change.
    registerReceiver(battery, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    getSystemService(ConnectivityManager::class.java).registerDefaultNetworkCallback(network)
    handler.post(checkBusy)
  }

  /** The notification: tapping it opens Clamor; "Quit" (unless already quitting) closes it. */
  private fun notification(text: String, withQuit: Boolean): Notification {
    val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
    val b = Notification.Builder(this, CHANNEL)
      .setContentTitle("Clamor")
      .setContentText(text)
      .setSmallIcon(R.mipmap.ic_launcher)
      .setContentIntent(open)
      .setOngoing(true)
    if (withQuit) {
      val quit = PendingIntent.getService(this, 1, Intent(this, ClamorService::class.java).setAction(ACTION_QUIT), PendingIntent.FLAG_IMMUTABLE)
      b.addAction(Notification.Action.Builder(null, "Quit", quit).build())
    }
    return b.build()
  }

  /** "Quit": clamor-node stops first (a member finishes its work and disconnects, up to
   *  15 s), then Clamor's screens close, the service stops and the process ends, so nothing is
   *  left running until Clamor is opened again. */
  private fun quit() {
    if (quitting) return
    quitting = true
    getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification("Stopping…", false))
    Thread {
      try {
        nativeStopNode()
      } catch (_: UnsatisfiedLinkError) {
        // The app's library is not loaded: the service was restarted on its own, without the
        // app, so no clamor-node is running.
      } catch (_: Exception) {}
      handler.post {
        try {
          getSystemService(ActivityManager::class.java).appTasks.forEach { it.finishAndRemoveTask() }
        } catch (_: Exception) {}
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
      }
    }.apply { name = "clamor-quit" }.start()
  }

  /** In the app's library (lib.rs): stops clamor-node, waiting for it. */
  private external fun nativeStopNode()
  private external fun nativeNetworkChanged()

  /** Wi-Fi came or went: away from home, Clamor tries the home network at once. */
  private val network = object : ConnectivityManager.NetworkCallback() {
    override fun onAvailable(n: Network) = nudge()
    override fun onLost(n: Network) = nudge()
    private fun nudge() { try { nativeNetworkChanged() } catch (e: UnsatisfiedLinkError) {} }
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

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_QUIT) {
      quit()
      return START_NOT_STICKY
    }
    return START_STICKY
  }

  override fun onDestroy() {
    try { unregisterReceiver(battery) } catch (_: Exception) {}
    try { getSystemService(ConnectivityManager::class.java).unregisterNetworkCallback(network) } catch (_: Exception) {}
    multicast?.let { if (it.isHeld) it.release() }
    handler.removeCallbacks(checkBusy)
    setBusy(false, false)
    releaseWake()
    super.onDestroy()
    // Quit: end the process (Clamor's runtime and clamor-node live in it), as the desktop app exits.
    if (quitting) handler.post { android.os.Process.killProcess(android.os.Process.myPid()) }
  }

  override fun onBind(intent: Intent?): IBinder? = null

  companion object {
    const val CHANNEL = "clamor"
    const val NOTIFICATION_ID = 1
    /** The notification's "Quit" button. */
    const val ACTION_QUIT = "io.github.amruthwo.Clamor.QUIT"
    /** Battery state for clamor-node: "<percent> <1 if plugged in>" (read by probe::read_power). */
    const val POWER_FILE = "power.txt"
    /** What clamor-node is doing: "<starting 0/1> <running 0/1>" (written by member.rs Slot). */
    const val BUSY_FILE = "busy.txt"
  }
}
