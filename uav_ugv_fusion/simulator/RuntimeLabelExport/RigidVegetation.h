#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
class UWorld;
class UStaticMesh;
class UStaticMeshComponent;
namespace RigidVegetation {
TSharedPtr<FJsonObject> Checkpoint(UWorld* World);
bool Selected(const FString& MeshPath);
bool IsFallenBranch(const FString& MeshPath);
void ApplyFallenBranchPolicy(UStaticMeshComponent* Component,const FString& SourceMesh);
UStaticMesh* CollisionMesh(UStaticMesh* Source);
bool LocalProbes(const FString& MeshPath,TArray<FVector>& Points,TArray<FVector>& Normals);
}
