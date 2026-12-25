// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "NativeDeepRL.h"

DEFINE_LOG_CATEGORY(LogDeepRL);

#define LOCTEXT_NAMESPACE "FNativeDeepRLModule"

void FNativeDeepRLModule::StartupModule()
{
	// This code will execute after your module is loaded into memory; the exact timing is specified in the .uplugin file per-module
}

void FNativeDeepRLModule::ShutdownModule()
{
	// This function may be called during shutdown to clean up your module.  For modules that support dynamic reloading,
	// we call this function before unloading the module.
}

#undef LOCTEXT_NAMESPACE
	
IMPLEMENT_MODULE(FNativeDeepRLModule, NativeDeepRL)
