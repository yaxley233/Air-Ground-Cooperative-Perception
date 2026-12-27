#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
class UWorld;
class UStaticMeshComponent;
namespace StreamedRockPhysics {
bool SmallRockSensorOnly(UWorld* World);
bool IsSmallRock(const FString& Mesh);
void ApplySmallRockPolicy(UStaticMeshComponent* Component);
// Called on the game thread before same-state image capture. Adds source
// association only; the capture/material/decoder algorithms are unchanged.
TSharedPtr<FJsonObject> Checkpoint(UWorld* World, const FString& Capture);
}
