package io.github.mininxd.interpolate.update

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.os.Build
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/** Receives PackageInstaller session results and shows Android's install confirmation. */
class InstallReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val status = intent.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE)
        when (status) {
            PackageInstaller.STATUS_PENDING_USER_ACTION -> {
                val confirm = if (Build.VERSION.SDK_INT >= 33) {
                    intent.getParcelableExtra(Intent.EXTRA_INTENT, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION") intent.getParcelableExtra(Intent.EXTRA_INTENT)
                }
                if (confirm != null) {
                    confirm.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    runCatching { context.startActivity(confirm) }
                        .onFailure { _result.value = "Could not open the installer: ${it.message}" }
                }
            }
            PackageInstaller.STATUS_SUCCESS -> _result.value = null
            else -> {
                val msg = intent.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE)
                Log.w("InstallReceiver", "Install failed ($status): $msg")
                _result.value = if (status == PackageInstaller.STATUS_FAILURE_ABORTED) "Installation was cancelled"
                else "Installation failed: ${msg ?: "status $status"}"
            }
        }
    }

    companion object {
        const val ACTION = "io.github.mininxd.interpolate.INSTALL_RESULT"
        private val _result = MutableStateFlow<String?>(null)
        /** Last install error, or null. */
        val result: StateFlow<String?> = _result.asStateFlow()
        fun clear() { _result.value = null }
    }
}
