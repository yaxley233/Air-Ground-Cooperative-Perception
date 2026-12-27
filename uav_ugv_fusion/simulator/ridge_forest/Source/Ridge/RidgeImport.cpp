#include "RidgeImport.h"
#include "Landscape.h"
#include "LandscapeInfo.h"
#include "LandscapeLayerInfoObject.h"
#include "Engine/StaticMesh.h"
#include "PhysicsEngine/BodySetup.h"
#include "Engine/World.h"
#include "Misc/FileHelper.h"
#include "Materials/MaterialInterface.h"
IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Ridge, "Ridge");
int32 URidgeImport::ShapeCount(UStaticMesh* Mesh) {
    if (!Mesh || !Mesh->GetBodySetup()) return -1;
    return Mesh->GetBodySetup()->AggGeom.GetElementCount();
}
AActor* URidgeImport::MakeTerrain(UWorld* World,const FString& Path, UMaterialInterface* Material)
{
    const int32 N=253;
    TArray<uint8> Raw;
    if(!World||!Material||!FFileHelper::LoadFileToArray(Raw,*(Path/TEXT("height.r16")))||Raw.Num()!=2*N*N) return nullptr;
    TMap<FGuid,TArray<uint16>> H;
    H.Add(FGuid()).Append(reinterpret_cast<const uint16*>(Raw.GetData()),N*N);
    TMap<FGuid,TArray<FLandscapeImportLayerInfo>> Layers;
    auto& List=Layers.Add(FGuid());
    for (FString Name: {FString("Dirt"),FString("Grass"),FString("Leaves"),FString("Gravel")}) {
        FString Asset=TEXT("/Game/RuralAustralia/Landscape/Layers/LandscapeLayer_")+Name+TEXT(".LandscapeLayer_")+Name;
        auto* Info=LoadObject<ULandscapeLayerInfoObject>(nullptr,*Asset);
        if(!Info)return nullptr;
        FLandscapeImportLayerInfo L(Info->LayerName);
        L.LayerInfo=Info;
        if(!FFileHelper::LoadFileToArray(L.LayerData,*(Path/(Name+TEXT(".r8"))))||L.LayerData.Num()!=N*N) return nullptr;
        List.Add(MoveTemp(L));
    }
    auto* Land=World->SpawnActor<ALandscape>(FVector(107400,-102600,0),FRotator::ZeroRotator);
    Land->bCanHaveLayersContent=false;
    Land->LandscapeMaterial=Material;
    Land->SetActorRelativeScale3D(FVector(100,100,50));
    Land->Import(FGuid::NewGuid(),0,0,N-1,N-1,1,63,H,TEXT(""),Layers,ELandscapeImportAlphamapType::Additive);
    if(!Land->GetLandscapeInfo())return nullptr;
    Land->GetLandscapeInfo()->UpdateLayerInfoMap(Land);
    Land->PostEditChange();
    Land->MarkPackageDirty();
    return Land;
}

#include "Components/InstancedStaticMeshComponent.h"
UInstancedStaticMeshComponent* URidgeImport::AddBatch(UWorld* World,UStaticMesh* Asset)
{
    AActor* Group=World->SpawnActor<AActor>(FVector(120000,-90000,0),FRotator::ZeroRotator);
    auto* C=NewObject<UInstancedStaticMeshComponent>(Group,TEXT("RidgeInstances"),RF_Transactional);
    Group->SetRootComponent(C);
    Group->AddInstanceComponent(C);
    C->SetMobility(EComponentMobility::Static);
    C->SetStaticMesh(Asset);
    C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    C->RegisterComponent();
    Group->SetActorLabel(Asset->GetName());
    Group->MarkPackageDirty();
    return C;
}
