# WorkManager instantiates workers reflectively.
-keep class io.github.mininxd.interpolate.work.** extends androidx.work.ListenableWorker { <init>(...); }

# LiteRT is driven through JNI, which looks classes and members up by name.
-keep class com.google.ai.edge.litert.** { *; }
-keep class org.tensorflow.lite.** { *; }
-dontwarn com.google.android.play.core.**
