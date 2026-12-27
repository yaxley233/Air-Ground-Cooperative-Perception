#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RidgeImport.generated.h"
UCLASS()
class RIDGE_API URidgeImport : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="Ridge")
    static AActor* MakeTerrain(UWorld* World,const FString& Path, UMaterialInterface* Material);
    UFUNCTION(BlueprintCallable, Category="Ridge")
    static int32 ShapeCount(UStaticMesh* Mesh);
    UFUNCTION(BlueprintCallable, Category="Ridge")
    static UInstancedStaticMeshComponent* AddBatch(UWorld* World, UStaticMesh* Asset);
};
