package io.github.mininxd.interpolate

import android.app.Application
import android.app.NotificationChannel
import android.app.NotificationManager

class InterpolateApp : Application() {
    override fun onCreate() {
        super.onCreate()
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_PROGRESS, getString(R.string.notif_channel), NotificationManager.IMPORTANCE_LOW),
        )
    }

    companion object {
        const val CHANNEL_PROGRESS = "progress"
    }
}
