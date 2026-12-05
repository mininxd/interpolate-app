plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// Signing values: env vars > gradle properties > defaults matching keystore/release.jks
fun signingValue(env: String, prop: String, default: String): String =
    System.getenv(env)?.takeIf { it.isNotBlank() }
        ?: (project.findProperty(prop) as String?)?.takeIf { it.isNotBlank() }
        ?: default

android {
    namespace = "io.github.mininxd.interpolate"
    compileSdk {
        version = release(37) {
            minorApiLevel = 2
        }
    }

    defaultConfig {
        applicationId = "io.github.mininxd.interpolate"
        minSdk = 29
        targetSdk = 36
        versionCode = 4
        versionName = "1.3"
        resourceConfigurations += "en"
        ndk {
            // arm64 covers practically every NPU/GPU phone; x86_64 is for emulators.
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
    }

    signingConfigs {
        create("release") {
            storeFile = rootProject.file(signingValue("INTERPOLATE_KEYSTORE", "interpolate.keystore", "keystore/release.jks"))
            storePassword = signingValue("INTERPOLATE_STORE_PASSWORD", "interpolate.storePassword", "interpolate-mininxd")
            keyAlias = signingValue("INTERPOLATE_KEY_ALIAS", "interpolate.keyAlias", "interpolate")
            keyPassword = signingValue("INTERPOLATE_KEY_PASSWORD", "interpolate.keyPassword", "interpolate-mininxd")
            enableV1Signing = false
            enableV2Signing = true
            enableV3Signing = true
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.getByName("release")
        }
        debug {
            applicationIdSuffix = ".debug"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
        // LiteRT's NPU provider loads vendor dispatch libraries from nativeLibraryDir,
        // so native libraries must be extracted at install time.
        jniLibs.useLegacyPackaging = true
    }
}

kotlin {
    jvmToolchain(17)
    compilerOptions {
        optIn.addAll(
            "androidx.compose.material3.ExperimentalMaterial3Api",
            "androidx.compose.material3.ExperimentalMaterial3ExpressiveApi",
        )
    }
}

base {
    archivesName.set("Interpolate-v1.3")
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.work.runtime.ktx)

    // Bundled ML Kit face detection for the experimental GFPGAN face enhancement (offline).
    implementation(libs.mlkit.face.detection)

    implementation(libs.litert)
    implementation(libs.litert.gpu)
    implementation(libs.litert.npu.qualcomm)
    implementation(libs.litert.npu.mediatek)
    implementation(libs.litert.npu.google.tensor)

    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.ui.graphics)
    implementation(libs.compose.ui.tooling.preview)
    implementation(libs.compose.material3)
    implementation(libs.compose.material.icons.extended)
    debugImplementation(libs.compose.ui.tooling)
    testImplementation(libs.junit)
}
