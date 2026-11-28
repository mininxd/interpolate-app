# WorkManager instantiates workers reflectively.
-keep class io.github.mininxd.interpolate.work.** extends androidx.work.ListenableWorker { <init>(...); }
