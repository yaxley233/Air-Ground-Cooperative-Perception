#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
class UWorld;
// Read game-thread exposed skeletal, rigid-body and Chaos wheel caches without
// ticking animation/physics or altering capture. Physics caches are named as such.
TSharedPtr<FJsonObject> CaptureVehicleSources(UWorld* World);
