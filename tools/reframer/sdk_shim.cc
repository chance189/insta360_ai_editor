// Builds the Insta360 MediaSDK's own command-line demo (example/main.cc, compiled unchanged) as our
// MediaSDKTest.exe, so we never run the prebuilt binary. `rf build-sdk` compiles this file.
//
// The exe lives in tools/reframer/sdk_build/, not next to the SDK's DLLs (the SDK folder is never
// modified). MediaSDK.dll is delay-loaded, and before the first SDK call we put the SDK's bin folder
// at the front of the DLL search path. That way MediaSDK.dll and everything it pulls in (CUDA,
// DirectML, onnxruntime, MSVC runtime) come from the SDK, not older copies in System32.
// The bin folder comes from REFRAMER_SDK_BIN, which `rf stitch` sets.

#include <windows.h>
#include <cstdio>

int ins_sdk_main(int argc, char* argv[]);

int main(int argc, char* argv[]) {
    wchar_t bin[32768];
    DWORD n = GetEnvironmentVariableW(L"REFRAMER_SDK_BIN", bin, 32768);
    if (n == 0 || n >= 32768) {
        fprintf(stderr, "error: REFRAMER_SDK_BIN is not set (run this through `rf stitch`)\n");
        return 2;
    }
    SetDllDirectoryW(bin);
    return ins_sdk_main(argc, argv);
}

#define main ins_sdk_main
#include "main.cc"
