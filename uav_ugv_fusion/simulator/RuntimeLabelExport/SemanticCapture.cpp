// Atomic same-world raster labels, for paused audits or continuous recording. Never save or modify source assets.
#include "SemanticCapture.h"
#include "StreamedRockPhysics.h"
#include "VehicleStateCapture.h"
#include "RigidVegetation.h"
#include <atomic>
#include "Misc/ScopeExit.h"
#include "Containers/Ticker.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Async/Async.h"
#include "HAL/PlatformTime.h"
#include "Engine/SceneCapture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/StaticMesh.h"
#include "Components/MeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "LandscapeComponent.h"
#include "LandscapeSubsystem.h"
#include "LandscapeMaterialInstanceConstant.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceConstant.h"
#include "Materials/MaterialExpressionVectorParameter.h"
#include "Materials/MaterialExpressionCustom.h"
#include "Materials/MaterialExpressionSetMaterialAttributes.h"
#include "Materials/MaterialExpressionLandscapeLayerSample.h"
#include "MaterialShared.h"
#include "ShaderCompiler.h"
#include "UObject/UObjectIterator.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/Crc.h"
#include "Misc/SecureHash.h"
#include "ImageUtils.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"
#include "RHISurfaceDataConversion.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "Kismet/GameplayStatics.h"
#include "AirSim.h"
AIRSIM_API void QueueNavigationShutter(TFunction<void()>&&);
AIRSIM_API uint64 BoundNavigationEpoch();
AIRSIM_API bool SaveLocalNavigationHistory(const FString&,const FString&,uint64);
AIRSIM_API bool SaveExposureWitness(const FString&,const FString&,uint64);
AIRSIM_API bool CaptureNavigationLidars(UWorld*, const FString&, uint64);

namespace {
bool SaveJson(const TSharedRef<FJsonObject>& J, const FString& Path) {
    FString S; FJsonSerializer::Serialize(J,TJsonWriterFactory<>::Create(&S));
    const FString Temporary=Path+TEXT(".part");
    return FFileHelper::SaveStringToFile(S,*Temporary) && IFileManager::Get().Move(*Path,*Temporary,true,true);
}
struct FLabelMaterials {
    TMap<UMaterialInterface*,UMaterialInstanceConstant*> Instances;
    TMap<UMaterial*,UMaterial*> Bases;
    TMap<UMaterial*,UMaterial*> TerrainBases;
    TArray<UObject*> Owned;
    TSharedPtr<FJsonObject> Rules;
    FString ShaderCacheKey;
    TArray<TSharedPtr<FJsonValue>> Sources;
    TMap<FString,UMaterialInstanceConstant*> Labels;
    bool bEncodingOverflow=false;
    template<typename T> T* Keep(T* O) { O->AddToRoot();Owned.Add(O);return O; }
    ~FLabelMaterials() { for(auto* O:Owned) O->RemoveFromRoot(); }
    int Class(const FString& Name) {
        const auto& A=Rules->GetArrayField(TEXT("classes"));
        for(int i=0;i<A.Num();++i) if(A[i]->AsString()==Name) return i;
        return 0;
    }
    int Semantic(const FString& Mesh, const FString& Material, const FString& Owner) {
        if(Owner.Contains(TEXT("Husky"))||Owner.Contains(TEXT("Drone"))) return Class(TEXT("vehicle"));
        if(Material.Contains(TEXT("Sky")) || Owner.Contains(TEXT("SkySphere"))) return Class(TEXT("sky"));
        if(Mesh.Contains(TEXT("Snake_"))) return Class(TEXT("animal"));
        if(Mesh.Contains(TEXT("/Vegetation/Tree_")) && (Material.EndsWith(TEXT("_Billboard"))||Material.EndsWith(TEXT("_Impostor")))) return Class(TEXT("tree_canopy"));
        for(auto V:Rules->GetArrayField(TEXT("material_rules"))) {
            auto R=V->AsObject(); if(!Mesh.Contains(R->GetStringField(TEXT("mesh_contains")))) continue;
            const TArray<TSharedPtr<FJsonValue>>* Suffixes;
            if(R->TryGetArrayField(TEXT("material_suffixes"),Suffixes)) {
                bool Match=false;for(auto S:*Suffixes) Match|=Material.EndsWith(S->AsString());
                if(!Match) continue;
            }
            return Class(R->GetStringField(TEXT("class")));
        }
        return 0;
    }
    UMaterial* Base(UMaterial* Original, bool Terrain) {
        auto& Cache=Terrain?TerrainBases:Bases;
        if(auto** Found=Cache.Find(Original)) return *Found;
        auto* M=Keep(DuplicateObject<UMaterial>(Original,GetTransientPackage(),MakeUniqueObjectName(GetTransientPackage(),UMaterial::StaticClass(),TEXT("LabelRaster"))));
        Cache.Add(Original,M);
        auto* D=M->GetEditorOnlyData();
        if(!Terrain) {M->bUsedWithInstancedStaticMeshes=true;M->bUsedWithSkeletalMesh=true;M->bUsedWithStaticLighting=true;}
        auto* Code=NewObject<UMaterialExpressionVectorParameter>(M);
        Code->ParameterName=TEXT("LabelAuditCode");Code->DefaultValue=FLinearColor(0,0,1);
        M->GetExpressionCollection().AddExpression(Code);
        UMaterialExpression* Output=Code;
        if(Terrain) {
            auto* Custom=NewObject<UMaterialExpressionCustom>(M);
            Custom->OutputType=CMOT_Float3;Custom->Inputs.Empty();
            FCustomInput ID;ID.InputName=TEXT("code");ID.Input.Connect(0,Code);Custom->Inputs.Add(ID);
            FString H=TEXT("float best=0; float cls=0;\n");int i=0;
            for(auto& Layer:Rules->GetObjectField(TEXT("landscape_layers"))->Values) {
                auto* Sample=NewObject<UMaterialExpressionLandscapeLayerSample>(M);
                Sample->ParameterName=FName(*(Rules->GetStringField(TEXT("landscape_parameter_prefix"))+Layer.Key));M->GetExpressionCollection().AddExpression(Sample);
                FString N=FString::Printf(TEXT("w%d"),i++);FCustomInput Input;
                Input.InputName=FName(*N);Input.Input.Connect(0,Sample);Custom->Inputs.Add(Input);
                H+=FString::Printf(TEXT("if(%s>best){best=%s;cls=%d;}\n"),*N,*N,Class(Layer.Value->AsString()));
            }
            Custom->Code=H+TEXT("float v=4.0*cls/255.0; float labelValue=v<=0.04045?v/12.92:pow((v+0.055)/1.055,2.4); return float3(labelValue,code.g,code.b);");
            M->GetExpressionCollection().AddExpression(Custom);Output=Custom;
        }
        // Modify only BaseColor. Keep the complete original material attribute
        // graph and shading model: these influence masked foliage evaluation.
        if(M->bUseMaterialAttributes) {
            auto* Set=NewObject<UMaterialExpressionSetMaterialAttributes>(M);
            Set->AttributeSetTypes={FMaterialAttributeDefinitionMap::GetID(MP_BaseColor)};
            Set->Inputs.SetNum(2);Set->Inputs[0]=D->MaterialAttributes;Set->Inputs[1].Connect(0,Output);
            M->GetExpressionCollection().AddExpression(Set);D->MaterialAttributes.Connect(0,Set);
        } else {
            D->BaseColor.UseConstant=false;
            D->BaseColor.Connect(0,Output);
        }
        M->PreEditChange(nullptr);
        if(!ShaderCacheKey.IsEmpty()) {
            // Random StateIds on duplication/edit defeat the disk shader cache.
            // Bind the transformed graph to its original state, exact rules,
            // and loaded module bytes; never reuse it across code changes.
            const FString Identity=ShaderCacheKey+TEXT("|")+Original->GetPathName()+TEXT("|")+
                Original->StateId.ToString()+TEXT("|")+(Terrain?TEXT("terrain"):TEXT("mesh"));
            FGuid::Parse(FMD5::HashAnsiString(*Identity),M->StateId);
            FPropertyChangedEvent Change(nullptr,EPropertyChangeType::Redirected);
            M->PostEditChangeProperty(Change); // Update expressions without regenerating StateId.
        } else M->PostEditChange(); // Unbound diagnostic callers remain uncached.
        // PostEditChange uses PrecompileMode::None in UE 5.2. A base without
        // a static-switch instance would otherwise compile on first draw and
        // silently render WorldGridMaterial during this atomic capture.
        M->CacheShaders(EMaterialShaderPrecompileMode::Default);
        return M;
    }
    UMaterialInterface* CloneChain(UMaterialInterface* O,bool Terrain) {
        if(auto* M=Cast<UMaterial>(O)) return Base(M,Terrain);
        // Terrain and mesh material hierarchies are disjoint in this map.
        if(auto** Found=Instances.Find(O)) return *Found;
        auto* Source=Cast<UMaterialInstanceConstant>(O);
        if(!Source) return nullptr; // Unsupported dynamic graph is never silently flattened.
        auto* Parent=CloneChain(Source->Parent,Terrain);if(!Parent)return nullptr;
        auto* Copy=Keep(DuplicateObject<UMaterialInstanceConstant>(Source,GetTransientPackage(),MakeUniqueObjectName(GetTransientPackage(),Source->GetClass(),TEXT("LabelInstance"))));
        FStaticParameterSet Static;Source->GetStaticParameterValues(Static);
        Copy->Parent=nullptr; // Initialize the newly duplicated transient hierarchy.
        Copy->SetParentEditorOnly(Parent);Copy->UpdateStaticPermutation(Static);Copy->PostEditChange();Instances.Add(O,Copy);return Copy;
    }
    UMaterialInstanceConstant* Label(UMaterialInterface* O,const FString& Mesh,const FString& Owner,bool Terrain) {
        if(!O)return nullptr;
        FString Key=Mesh+TEXT("|")+O->GetPathName()+TEXT("|")+(Terrain?TEXT("terrain"):FString::FromInt(Semantic(Mesh,O->GetPathName(),Owner)));
        if(auto** Found=Labels.Find(Key)) return *Found;
        if(Sources.Num()>=4095 || Rules->GetArrayField(TEXT("classes")).Num()>64) {bEncodingOverflow=true;return nullptr;}
        auto* Chain=CloneChain(O,Terrain);if(!Chain)return nullptr;
        UMaterialInstanceConstant* I=Terrain?static_cast<UMaterialInstanceConstant*>(Keep(NewObject<ULandscapeMaterialInstanceConstant>(GetTransientPackage()))):Keep(NewObject<UMaterialInstanceConstant>(GetTransientPackage()));
        I->SetParentEditorOnly(Chain);
        if(Terrain) {
            FStaticParameterSet Static;Chain->GetStaticParameterValues(Static);
            for(auto* P=Cast<UMaterialInstance>(O);P;P=Cast<UMaterialInstance>(P->Parent)) {
                const auto& Weights=P->GetEditorOnlyStaticParameters().TerrainLayerWeightParameters;
                if(Weights.Num()) {Static.EditorOnly.TerrainLayerWeightParameters=Weights;break;}
            }
            I->UpdateStaticPermutation(Static);
        }
        int ID=Sources.Num()+1,C=Terrain?0:Semantic(Mesh,O->GetPathName(),Owner);
        FVectorParameterValue Value;Value.ParameterInfo=FMaterialParameterInfo(TEXT("LabelAuditCode"));
        // Separate symbols by four sRGB codes. Hardware sRGB decoding has
        // finite precision; guard bands avoid mistaking roundoff for a blend.
        Value.ParameterValue=FLinearColor(FColor(C*4,(ID%64)*4,(ID/64)*4));I->VectorParameterValues.Add(Value);I->PostEditChange();
        auto S=MakeShared<FJsonObject>();S->SetNumberField(TEXT("id"),ID);S->SetNumberField(TEXT("class_id"),C);
        S->SetStringField(TEXT("mesh"),Mesh);S->SetStringField(TEXT("material"),O->GetPathName());
        S->SetBoolField(TEXT("terrain"),Terrain);S->SetNumberField(TEXT("blend_mode"),O->GetBlendMode());
        S->SetStringField(TEXT("base_material"),O->GetMaterial()->GetPathName());
        S->SetBoolField(TEXT("base_color_constant"),O->GetMaterial()->GetEditorOnlyData()->BaseColor.UseConstant);
        S->SetBoolField(TEXT("material_attributes"),O->GetMaterial()->bUseMaterialAttributes);
        S->SetBoolField(TEXT("original_static_lighting"),O->GetMaterial()->bUsedWithStaticLighting);
        Sources.Add(MakeShared<FJsonValueObject>(S));Labels.Add(Key,I);return I;
    }
};
struct FSlot { UMeshComponent* C;int Slot;UMaterialInterface* Old;UMaterialInterface* Label; };
struct FLand { ULandscapeComponent* C;TArray<TObjectPtr<UMaterialInstanceConstant>> Old,Labels; };
// Cached shader hierarchy is reused across frames, never saved into source assets.
TUniquePtr<FLabelMaterials> CachedMaterials;
TWeakObjectPtr<UWorld> CachedWorld;
FString CachedRules;
TWeakObjectPtr<UWorld> NavigationWorld;
TMap<FString,TWeakObjectPtr<ASceneCapture2D>> NavigationCameras;
struct FCamera { ASceneCapture2D* Actor;UTextureRenderTarget2D* RT;FString Name;int W,H; };
// Conservative world AABB/frustum test, using the same primitive bounds as
// rendering. This skips only substitutions outside both capture frusta.
bool VisibleToCameras(const UPrimitiveComponent* Primitive,const TArray<FCamera>& Cameras) {
    const auto& B=Primitive->Bounds;
    if(B.Origin.ContainsNaN() || B.BoxExtent.ContainsNaN())return true;
    for(const auto& C:Cameras) {
        const FVector Delta=B.Origin-C.Actor->GetActorLocation();
        const FQuat Rotation=C.Actor->GetActorQuat();
        const FVector Forward=Rotation.GetForwardVector(),Right=Rotation.GetRightVector(),Up=Rotation.GetUpVector();
        const double H=FMath::Tan(FMath::DegreesToRadians(C.Actor->GetCaptureComponent2D()->FOVAngle*0.5));
        const double V=H*C.H/C.W;
        bool Visible=true;
        for(const FVector& Normal:{Forward,Forward*H+Right,Forward*H-Right,Forward*V+Up,Forward*V-Up}) {
            const double Radius=FVector::DotProduct(Normal.GetAbs(),B.BoxExtent);
            // A 1 cm margin keeps round-off at the frustum boundary conservative.
            if(FVector::DotProduct(Normal,Delta)+Radius+Normal.Size()<0){Visible=false;break;}
        }
        if(Visible)return true;
    }
    return false;
}
std::atomic<bool> CaptureBusy{false};
struct FPendingReadback {
    TUniquePtr<FRHIGPUTextureReadback> Buffer;
    FString File;
    int W,H;
    bool Depth;
};
struct FCaptureOutput {
    TArray<FPendingReadback> Pending;
    TMap<FString,TArray<FColor>> RGBFiles;
    TMap<FString,FIntPoint> RGBSizes;
    FString Out,ReportText;
    double WallStart;
    double ReadbackReady=0,ReadbackCopyMs=0;
    bool RawRGB=false,VerifyRawRGB=false;
    std::atomic<bool> PollQueued{false},Collected{false};
};
// Poll GPU fences without holding the game thread. The staging textures contain
// the already-submitted same-state passes, so the world may safely advance.
void CollectWhenReady(TSharedRef<FCaptureOutput,ESPMode::ThreadSafe> Output) {
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Output](float) {
        if(Output->Collected.load())return false;
        if(Output->PollQueued.exchange(true))return true;
        ENQUEUE_RENDER_COMMAND(LabelPollReadbacks)([Output](FRHICommandListImmediate& Cmd) {
            for(auto& P:Output->Pending) if(!P.Buffer->IsReady()) {
                Output->PollQueued.store(false);return;
            }
            Output->ReadbackReady=FPlatformTime::Seconds();
            TMap<FString,TArray<uint8>> Files;
            bool OK=true;
            for(auto& P:Output->Pending) {
                int32 Pitch=0;
                const auto* Data=static_cast<const FLinearColor*>(P.Buffer->Lock(Pitch));
                if(Data && Pitch>=P.W) {
                    TArray<uint8> Bytes;
                    const int Channels=P.Depth?1:4;
                    Bytes.SetNumUninitialized(P.W*P.H*Channels*sizeof(float));
                    if(P.Depth) {
                        auto* Dest=reinterpret_cast<float*>(Bytes.GetData());
                        for(int y=0;y<P.H;++y)for(int x=0;x<P.W;++x)
                            Dest[y*P.W+x]=Data[y*Pitch+x].R;
                    } else for(int y=0;y<P.H;++y)
                        FMemory::Memcpy(Bytes.GetData()+y*P.W*sizeof(FLinearColor),Data+y*Pitch,P.W*sizeof(FLinearColor));
                    Files.Add(P.File,MoveTemp(Bytes));
                } else OK=false;
                if(Data)P.Buffer->Unlock();
            }
            Output->ReadbackCopyMs=(FPlatformTime::Seconds()-Output->ReadbackReady)*1000;
            Output->Pending.Empty();
            Output->Collected.store(true);
            Async(EAsyncExecution::ThreadPool,[Output,OK,Files=MoveTemp(Files)]() mutable {
                bool Saved=OK,RGBEqual=true;
                double ConvertMs=0,RGBWriteMs=0;
                for(auto& Entry:Output->RGBSizes) {
                    const auto Size=Entry.Value;
                    auto* Raw=Files.Find(Entry.Key+TEXT("_rgb.rgba32f"));
                    if(!Raw) {Saved=false;continue;}
                    double ConvertStart=FPlatformTime::Seconds();
                    TArray<FColor> RGB;RGB.SetNumUninitialized(Size.X*Size.Y);
                    // Identical helper/flags to UE 5.2 Vulkan ReadPixels, including
                    // its min/max normalization and gamma conversion.
                    ConvertRawR32G32B32A32DataToFColor(Size.X,Size.Y,Raw->GetData(),Size.X*sizeof(FLinearColor),RGB.GetData(),true);
                    if(auto* Reference=Output->RGBFiles.Find(Entry.Key))
                        RGBEqual&=Reference->Num()==RGB.Num() && FMemory::Memcmp(Reference->GetData(),RGB.GetData(),RGB.Num()*sizeof(FColor))==0;
                    ConvertMs+=(FPlatformTime::Seconds()-ConvertStart)*1000;
                    double WriteStart=FPlatformTime::Seconds();
                    if(Output->RawRGB) {
                        TArrayView<const uint8> RawPixels(reinterpret_cast<const uint8*>(RGB.GetData()),RGB.Num()*sizeof(FColor));
                        Saved&=FFileHelper::SaveArrayToFile(RawPixels,*(Output->Out/(Entry.Key+TEXT("_rgb.bgra8"))));
                    }
                    if(!Output->RawRGB || Output->VerifyRawRGB) {
                    TArray64<uint8> PNG;
                    FImageUtils::PNGCompressImageArray(Size.X,Size.Y,
                        TArrayView64<const FColor>(RGB.GetData(),RGB.Num()),PNG);
                    Saved&=FFileHelper::SaveArrayToFile(PNG,*(Output->Out/(Entry.Key+TEXT("_rgb.png"))));
                    }
                    RGBWriteMs+=(FPlatformTime::Seconds()-WriteStart)*1000;
                    Files.Remove(Entry.Key+TEXT("_rgb.rgba32f"));
                }
                bool CullingEqual=true;
                for(const auto& Entry:Output->RGBSizes) {
                    for(const FString& Kind:{FString(TEXT("semantic.rgba32f")),FString(TEXT("label_depth.r32f")),FString(TEXT("depth.r32f"))}) {
                        const FString Key=Entry.Key+TEXT("_verify_")+Kind;
                        if(const auto* Reference=Files.Find(Key)) {
                            const auto* Selected=Files.Find(Entry.Key+TEXT("_")+Kind);
                            CullingEqual&=Selected && Selected->Num()==Reference->Num()
                                && FMemory::Memcmp(Selected->GetData(),Reference->GetData(),Reference->Num())==0;
                        }
                    }
                }
                Saved&=RGBEqual && CullingEqual;
                for(auto& Entry:Files)Saved&=FFileHelper::SaveArrayToFile(Entry.Value,*(Output->Out/Entry.Key));
                TSharedPtr<FJsonObject> Final;
                FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Output->ReportText),Final);
                bool VerifyCulling=false;
                Final->GetObjectField(TEXT("request"))->TryGetBoolField(TEXT("verify_swap_culling"),VerifyCulling);
                if(VerifyCulling)Final->SetBoolField(TEXT("swap_culling_bit_exact"),CullingEqual);
                if(Output->RGBFiles.Num())Final->SetBoolField(TEXT("rgb_readback_bit_exact"),RGBEqual);
                Final->SetBoolField(TEXT("complete"),Saved && Final->GetBoolField(TEXT("complete")));
                Final->SetNumberField(TEXT("readback_ready_seconds"),Output->ReadbackReady-Output->WallStart);
                Final->SetNumberField(TEXT("readback_copy_ms"),Output->ReadbackCopyMs);
                Final->SetNumberField(TEXT("rgb_conversion_ms"),ConvertMs);
                Final->SetNumberField(TEXT("rgb_write_ms"),RGBWriteMs);
                Final->SetNumberField(TEXT("snapshot_wall_seconds"),FPlatformTime::Seconds()-Output->WallStart);
                if(!Saved)Final->SetStringField(TEXT("error"),TEXT("Snapshot readback or write failed"));
                // Release before publishing: a client observing the manifest may
                // immediately submit the next capture; all GPU resources are gone.
                CaptureBusy.store(false);
                SaveJson(Final.ToSharedRef(),Output->Out/TEXT("snapshot.json"));
            });
        });
        return true;
    }),0.005f);
}
}

static void CaptureSemanticSnapshotNow(const TArray<FString>& Args) {
    if(Args.Num()!=1)return;
    FString Text;if(!FFileHelper::LoadFileToString(Text,*Args[0]))return;
    TSharedPtr<FJsonObject> Request;if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Request))return;
    FString Out=Request->GetStringField(TEXT("output"));
    auto Report=MakeShared<FJsonObject>();Report->SetBoolField(TEXT("complete"),false);
    if(FPaths::FileExists(Out/TEXT("snapshot.json")))return;
    if(CaptureBusy.exchange(true)) {
        Report->SetStringField(TEXT("error"),TEXT("Another label capture is still in flight"));
        SaveJson(Report,Out/TEXT("snapshot.json"));return;
    }
    bool Deferred=false;
    ON_SCOPE_EXIT {if(!Deferred)CaptureBusy.store(false);};
    UWorld* World=nullptr;
    for(TObjectIterator<UWorld> It;It;++It) if(It->WorldType==EWorldType::Game || It->WorldType==EWorldType::PIE) {World=*It;break;}
    bool Live=false,Prepare=false;
    Request->TryGetBoolField(TEXT("allow_live_capture"),Live);
    Request->TryGetBoolField(TEXT("prepare_only"),Prepare);
    const double WallStart=FPlatformTime::Seconds();
    if(!World || (Live?UGameplayStatics::IsGamePaused(World):!UGameplayStatics::IsGamePaused(World))) {
        Report->SetStringField(TEXT("error"),TEXT("Live capture requires running world; legacy audit requires paused world"));SaveJson(Report,Out/TEXT("snapshot.json"));return;
    }
    if(World->GetOutermost()->GetName()!=Request->GetStringField(TEXT("map"))) {
        Report->SetStringField(TEXT("error"),TEXT("Actual map does not match request"));SaveJson(Report,Out/TEXT("snapshot.json"));return;
    }
    bool RGBOnly=false;Request->TryGetBoolField(TEXT("navigation_rgb_only"),RGBOnly);
    bool ReuseCamera=false;Request->TryGetBoolField(TEXT("navigation_reuse_camera"),ReuseCamera);ReuseCamera&=RGBOnly;
    if(NavigationWorld.Get()!=World){NavigationCameras.Empty();NavigationWorld=World;}
    if(!RGBOnly) {
    Report->SetObjectField(TEXT("streamed_rock_state"),StreamedRockPhysics::Checkpoint(World,Out));
    if(auto* Landscape=World->GetSubsystem<ULandscapeSubsystem>())
        Report->SetNumberField(TEXT("landscape_physical_material_outdated_before"),Landscape->GetOudatedPhysicalMaterialComponentsCount());
    TArray<TSharedPtr<FJsonValue>> PhysicalMaterialAudit;
    for(TObjectIterator<ULandscapeComponent> It;It;++It) {
        auto* C=*It;if(C->GetWorld()!=World || !C->IsRegistered() || C->ComponentHasTag(TEXT("TrajectoryReplayOriginal")))continue;
        auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("component"),C->GetPathName());
        Item->SetNumberField(TEXT("stored_hash"),C->PhysicalMaterialHash);
        // UE 5.2's CalculatePhysicalMaterialTaskHash is not module-exported.
        // Mirror its material-state hash for read-only diagnostics.
        uint32 ExpectedHash=0;UMaterialInterface* PhysicalMaterialSource=C->GetLandscapeMaterial();
        while(auto* MIC=Cast<UMaterialInstanceConstant>(PhysicalMaterialSource)) {
            ExpectedHash=FCrc::TypeCrc32(MIC->ParameterStateId,ExpectedHash);PhysicalMaterialSource=MIC->Parent;
        }
        if(auto* Base=Cast<UMaterial>(PhysicalMaterialSource))ExpectedHash=FCrc::TypeCrc32(Base->StateId,ExpectedHash);
        Item->SetNumberField(TEXT("expected_hash"),ExpectedHash);
        Item->SetNumberField(TEXT("transient_last_saved_hash"),C->LastSavedPhysicalMaterialHash);
        Item->SetBoolField(TEXT("package_dirty"),C->GetPackage()->IsDirty());
        PhysicalMaterialAudit.Add(MakeShared<FJsonValueObject>(Item));
    }
    Report->SetArrayField(TEXT("landscape_physical_material_audit"),PhysicalMaterialAudit);
    } // Navigation RGB does not collect evaluation or scene-source audits.
    FString RuleKey;FJsonSerializer::Serialize(Request->GetObjectField(TEXT("rules")).ToSharedRef(),TJsonWriterFactory<>::Create(&RuleKey));
    FString ModuleHash;Request->TryGetStringField(TEXT("module_binary_sha256"),ModuleHash);
    const FString CacheKey=RuleKey+TEXT("|")+ModuleHash;
    if(!CachedMaterials || CachedWorld.Get()!=World || CachedRules!=CacheKey) {
        CachedMaterials=MakeUnique<FLabelMaterials>();CachedMaterials->Rules=Request->GetObjectField(TEXT("rules"));
        if(ModuleHash.Len()==64)CachedMaterials->ShaderCacheKey=TEXT("label-graph-v1|")+CacheKey;
        CachedWorld=World;CachedRules=CacheKey;
    }
    FLabelMaterials& Materials=*CachedMaterials;
    const int PreviousMaterials=Materials.Labels.Num();
    TArray<FSlot> Slots;TArray<FLand> Lands;TArray<FCamera> Cameras;
    TArray<TSharedPtr<FJsonValue>> Unsupported;
    if(!RGBOnly) {
    // Build all clones before touching components or capturing RGB.
    for(TObjectIterator<UMeshComponent> It;It;++It) {
        auto* C=*It;if(C->GetWorld()!=World || !C->IsRegistered() || C->ComponentHasTag(TEXT("TrajectoryReplayOriginal")))continue;
        FString Mesh=C->GetClass()->GetName();
        if(auto* S=Cast<UStaticMeshComponent>(C)) if(S->GetStaticMesh())Mesh=S->GetStaticMesh()->GetPathName();
        for(int i=0;i<C->GetNumMaterials();++i) {
            auto* O=C->GetMaterial(i);auto* L=Materials.Label(O,Mesh,C->GetOwner()->GetName(),false);
            if(L) Slots.Add({C,i,O,L});else Unsupported.Add(MakeShared<FJsonValueString>(C->GetPathName()));
        }
    }
    for(TObjectIterator<ULandscapeComponent> It;It;++It) {
        auto* C=*It;if(C->GetWorld()!=World||!C->IsRegistered())continue;
        FLand Land;Land.C=C;Land.Old=C->MaterialInstances;
        for(auto Entry:C->MaterialInstances) {
            auto* O=Entry.Get();
            auto* L=Materials.Label(O,TEXT("Landscape"),C->GetOwner()->GetName(),true);
            Land.Labels.Add(L?L:O);if(!L)Unsupported.Add(MakeShared<FJsonValueString>(C->GetPathName()));
        }
        Lands.Add(Land);
    }
    if(Materials.bEncodingOverflow) {
        Report->SetStringField(TEXT("error"),TEXT("Semantic encoding supports at most 64 classes and 4095 material sources"));
        SaveJson(Report,Out/TEXT("snapshot.json"));return;
    }
    if(Materials.Labels.Num()!=PreviousMaterials) GShaderCompilingManager->FinishAllCompilation();
    FlushRenderingCommands();
    FString MissingShader;
    ENQUEUE_RENDER_COMMAND(LabelValidateShaders)([&](FRHICommandListImmediate&) {
        for(auto& Entry:Materials.Labels) {
            const auto* Resource=Entry.Value->GetRenderProxy()->GetMaterialNoFallback(World->FeatureLevel);
            if(!Resource || !Resource->IsRenderingThreadShaderMapComplete()) MissingShader+=Entry.Key+TEXT("; ");
        }
    });
    FlushRenderingCommands();
    if(!MissingShader.IsEmpty()) {
        Report->SetStringField(TEXT("error"),TEXT("Label material would use a fallback shader: ")+MissingShader);
        SaveJson(Report,Out/TEXT("snapshot.json"));return;
    }
    for(auto* Object:Materials.Owned) if(auto* M=Cast<UMaterialInterface>(Object)) {
        if(auto* Resource=M->GetMaterialResource(World->FeatureLevel)) if(Resource->GetCompileErrors().Num()) {
            Report->SetStringField(TEXT("error"),TEXT("Label shader compilation failed: ")+FString::Join(Resource->GetCompileErrors(),TEXT("; ")));
            SaveJson(Report,Out/TEXT("snapshot.json"));return;
        }
    }
    if(Prepare) {
        Report->SetBoolField(TEXT("complete"),true);Report->SetBoolField(TEXT("prepared"),true);
        Report->SetNumberField(TEXT("material_sources"),Materials.Sources.Num());
        Report->SetNumberField(TEXT("wall_seconds"),FPlatformTime::Seconds()-WallStart);
        SaveJson(Report,Out/TEXT("snapshot.json"));return;
    }
    } // Full supervision path remains unchanged unless explicitly opted out.
    // Resolve live camera transforms inside the capture callback, never from an
    // earlier RPC pose. Both label and canonical RGB use these exact transforms.
    bool Joint=false;Request->TryGetBoolField(TEXT("joint_navigation_shutter"),Joint);
    bool bLocalOdometry=false;Request->TryGetBoolField(TEXT("local_odometry_shutter"),bLocalOdometry);
    const uint64 Epoch=(Joint || bLocalOdometry)?BoundNavigationEpoch():0;
    const double TriggerWorld=World->GetTimeSeconds();
    const uint64 TriggerFrame=GFrameCounter;
    if(Joint && (!Live || !RGBOnly || !CaptureNavigationLidars(World,Out,Epoch))) {
        Report->SetStringField(TEXT("error"),TEXT("Native paired LiDAR trigger failed"));SaveJson(Report,Out/TEXT("snapshot.json"));return;
    }
    bool ResolvePausedVehicle=false;Request->TryGetBoolField(TEXT("resolve_paused_vehicle_pose"),ResolvePausedVehicle);
    if(Live || ResolvePausedVehicle) for(auto V:Request->GetArrayField(TEXT("cameras"))) {
        auto J=V->AsObject();AActor* Vehicle=nullptr;
        FString VehicleName=J->GetStringField(TEXT("name"));J->TryGetStringField(TEXT("vehicle_name"),VehicleName);
        for(TActorIterator<AActor> It(World);It;++It) if(It->GetName()==VehicleName) {Vehicle=*It;break;}
        if(!Vehicle) {
            Report->SetStringField(TEXT("error"),TEXT("Live camera vehicle not found"));SaveJson(Report,Out/TEXT("snapshot.json"));return;
        }
        auto Mount=J->GetArrayField(TEXT("mount_position_cm"));auto R=J->GetArrayField(TEXT("mount_pitch_yaw_roll"));
        const FTransform Local(FRotator(R[0]->AsNumber(),R[1]->AsNumber(),R[2]->AsNumber()),FVector(Mount[0]->AsNumber(),Mount[1]->AsNumber(),Mount[2]->AsNumber()));
        const FTransform Body=Vehicle->GetActorTransform();
        const FTransform Pose=Local*Body;auto P=Pose.GetLocation();auto Q=Pose.GetRotation();
        auto BP=Body.GetLocation();auto BQ=Body.GetRotation();
        J->SetStringField(TEXT("pose_airlib_ns"),FString::Printf(TEXT("%llu"),
            static_cast<unsigned long long>((Joint || bLocalOdometry)?Epoch:GetAirSimSensorClockNanos())));
        if(Joint) {
            J->SetNumberField(TEXT("shutter_frame"),GFrameCounter);
            J->SetStringField(TEXT("pose_read_ns"),FString::Printf(TEXT("%llu"),(unsigned long long)GetAirSimSensorClockNanos()));
        }
        if(bLocalOdometry && J->GetStringField(TEXT("name"))!=TEXT("Overview") &&
           !SaveLocalNavigationHistory(Out,VehicleName,Epoch)) {
            Report->SetStringField(TEXT("error"),TEXT("Missing local odometry history")); SaveJson(Report,Out/TEXT("snapshot.json")); return;
        }
        bool Witness=false;Request->TryGetBoolField(TEXT("record_state_epoch"),Witness);
        if(Witness && J->GetStringField(TEXT("name"))!=TEXT("Overview")) {
            const uint64 SensorTime=FCString::Strtoui64(*J->GetStringField(TEXT("pose_airlib_ns")),nullptr,10);
            if(!SaveExposureWitness(Out,VehicleName,SensorTime)) {
                Report->SetStringField(TEXT("error"),TEXT("State provenance missing"));SaveJson(Report,Out/TEXT("snapshot.json"));return;
            }
        }
        J->SetNumberField(TEXT("pose_engine_monotonic_seconds"),FPlatformTime::Seconds());
        J->SetNumberField(TEXT("pose_world_seconds"),World->GetTimeSeconds());
        J->SetArrayField(TEXT("vehicle_position_cm"),{MakeShared<FJsonValueNumber>(BP.X),MakeShared<FJsonValueNumber>(BP.Y),MakeShared<FJsonValueNumber>(BP.Z)});
        J->SetArrayField(TEXT("vehicle_quaternion_xyzw"),{MakeShared<FJsonValueNumber>(BQ.X),MakeShared<FJsonValueNumber>(BQ.Y),MakeShared<FJsonValueNumber>(BQ.Z),MakeShared<FJsonValueNumber>(BQ.W)});
        J->SetArrayField(TEXT("position_cm"),{MakeShared<FJsonValueNumber>(P.X),MakeShared<FJsonValueNumber>(P.Y),MakeShared<FJsonValueNumber>(P.Z)});
        J->SetArrayField(TEXT("quaternion_xyzw"),{MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)});
        J->SetStringField(TEXT("pose_source"),TEXT("game-thread vehicle transform * configured camera mount"));
    }
    for(auto V:Request->GetArrayField(TEXT("cameras"))) {
        auto J=V->AsObject();FCamera C;C.Name=J->GetStringField(TEXT("name"));C.W=J->GetIntegerField(TEXT("width"));C.H=J->GetIntegerField(TEXT("height"));
        if(!J->HasTypedField<EJson::Array>(TEXT("position_cm")) || !J->HasTypedField<EJson::Array>(TEXT("quaternion_xyzw")) ||
           J->GetArrayField(TEXT("position_cm")).Num()!=3 || J->GetArrayField(TEXT("quaternion_xyzw")).Num()!=4) {
            Report->SetStringField(TEXT("error"),TEXT("Camera pose missing; paused vehicle requests require resolve_paused_vehicle_pose"));
            SaveJson(Report,Out/TEXT("snapshot.json"));return;
        }
        auto P=J->GetArrayField(TEXT("position_cm"));auto Q=J->GetArrayField(TEXT("quaternion_xyzw"));
        C.Actor=ReuseCamera?NavigationCameras.FindRef(C.Name).Get():nullptr;
        if(C.Actor){auto* Target=C.Actor->GetCaptureComponent2D()->TextureTarget.Get();
            if(!Target || Target->SizeX!=C.W || Target->SizeY!=C.H){C.Actor->Destroy();C.Actor=nullptr;}}
        const bool NewCamera=!C.Actor;
        if(NewCamera)C.Actor=World->SpawnActor<ASceneCapture2D>();
        if(ReuseCamera)NavigationCameras.Add(C.Name,C.Actor);
        C.Actor->SetActorLocationAndRotation(FVector(P[0]->AsNumber(),P[1]->AsNumber(),P[2]->AsNumber()),FQuat(Q[0]->AsNumber(),Q[1]->AsNumber(),Q[2]->AsNumber(),Q[3]->AsNumber()));
        auto* Capture=C.Actor->GetCaptureComponent2D();Capture->bCaptureEveryFrame=false;Capture->bCaptureOnMovement=false;
        Capture->FOVAngle=J->GetNumberField(TEXT("fov"));Capture->ShowFlags.SetTemporalAA(false);Capture->ShowFlags.SetAntiAliasing(false);Capture->ShowFlags.SetMotionBlur(false);
        Capture->ShowFlags.SetDepthOfField(false);Capture->ShowFlags.SetScreenPercentage(false);
        Capture->ShowFlags.SetInstancedFoliage(true);Capture->ShowFlags.SetInstancedGrass(true);
        Capture->ShowFlags.SetDecals(false); // Explicit profile: decals have no independent surface label.
        Capture->HiddenComponents.Empty();
        for(TObjectIterator<UMeshComponent> It;It;++It)
            if(It->GetWorld()==World&&It->ComponentHasTag(TEXT("TrajectoryReplayOriginal")))Capture->HiddenComponents.Add(*It);
        if(NewCamera){C.RT=NewObject<UTextureRenderTarget2D>(C.Actor);C.RT->RenderTargetFormat=RTF_RGBA32f;C.RT->bForceLinearGamma=true;C.RT->InitAutoFormat(C.W,C.H);C.RT->ClearColor=FLinearColor::Black;Capture->TextureTarget=C.RT;}
        else C.RT=Capture->TextureTarget;
        Cameras.Add(C);
    }
    bool CullSwaps=true,VerifyCulling=false;
    Request->TryGetBoolField(TEXT("cull_material_swaps"),CullSwaps);
    Request->TryGetBoolField(TEXT("verify_swap_culling"),VerifyCulling);
    const auto AllSlots=Slots;const auto AllLands=Lands;
    if(CullSwaps) {
        Slots.RemoveAll([&](const FSlot& S){return !VisibleToCameras(S.C,Cameras);});
        Lands.RemoveAll([&](const FLand& L){return !VisibleToCameras(L.C,Cameras);});
    }
    Report->SetNumberField(TEXT("total_mesh_material_slots"),AllSlots.Num());
    Report->SetNumberField(TEXT("swapped_mesh_material_slots"),Slots.Num());
    Report->SetNumberField(TEXT("total_landscape_components"),AllLands.Num());
    Report->SetNumberField(TEXT("swapped_landscape_components"),Lands.Num());
    bool OK=true;
    // Native render passes remain atomic, but compression and disk writes do not
    // occupy the game thread. Manifest is committed only after all payloads.
    auto Output=MakeShared<FCaptureOutput,ESPMode::ThreadSafe>();
    Output->Out=Out;Output->WallStart=WallStart;
    if(RGBOnly)Request->TryGetBoolField(TEXT("navigation_raw_rgb"),Output->RawRGB);
    Request->TryGetBoolField(TEXT("verify_raw_rgb"),Output->VerifyRawRGB);
    auto& RGBFiles=Output->RGBFiles;auto& RGBSizes=Output->RGBSizes;
    auto& PendingReadbacks=Output->Pending;
    auto FloatCapture=[&](FCamera& C,const FString& Suffix) {
        auto* Capture=C.Actor->GetCaptureComponent2D();Capture->CaptureScene();
        // UE 5.2 Vulkan ReadLinearColorPixels routes through 8-bit FColor.
        // Copy RGBA32F staging data directly so IDs and metric depth stay exact.
        FPendingReadback Pending;Pending.Buffer=MakeUnique<FRHIGPUTextureReadback>(TEXT("LabelRGBA32F"));
        Pending.Depth=Suffix.EndsWith(TEXT("_depth.rgba32f"));
        Pending.File=C.Name+(Pending.Depth?Suffix.Replace(TEXT(".rgba32f"),TEXT(".r32f")):Suffix);
        Pending.W=C.W;Pending.H=C.H;
        auto* Readback=Pending.Buffer.Get();PendingReadbacks.Add(MoveTemp(Pending));
        auto* Resource=C.RT->GameThread_GetRenderTargetResource();
        ENQUEUE_RENDER_COMMAND(LabelQueueReadback)([Resource,Readback](FRHICommandListImmediate& Cmd) {
            Cmd.Transition(FRHITransitionInfo(Resource->GetRenderTargetTexture(),ERHIAccess::Unknown,ERHIAccess::CopySrc));
            Readback->EnqueueCopy(Cmd,Resource->GetRenderTargetTexture());
            Cmd.Transition(FRHITransitionInfo(Resource->GetRenderTargetTexture(),ERHIAccess::CopySrc,ERHIAccess::SRVMask));
        });
        return true; // Render/copy commands are ordered; no per-pass CPU fence.
    };
    const double StartTime=World->GetTimeSeconds();
    if(!RGBOnly) {
        Report->SetObjectField(TEXT("vehicle_sources"),CaptureVehicleSources(World));
        Report->SetObjectField(TEXT("rigid_vegetation"),RigidVegetation::Checkpoint(World));
    }
    const uint64 RenderAirLibNs=GetAirSimSensorClockNanos();
    const double RenderEngineMonotonicSeconds=FPlatformTime::Seconds();
    auto* MaterialTime=IConsoleManager::Get().FindConsoleVariable(TEXT("r.Test.OverrideTimeMaterialExpressions"));
    const float OldMaterialTime=MaterialTime->GetFloat();MaterialTime->Set(float(StartTime));
    bool VerifyRGB=false;Request->TryGetBoolField(TEXT("verify_rgb_readback"),VerifyRGB);
    // All passes execute within this single game-thread callback: no world tick.
    for(auto& C:Cameras) {
        auto* Capture=C.Actor->GetCaptureComponent2D();Capture->CaptureSource=SCS_FinalColorLDR;
        Capture->PostProcessSettings.bOverride_AutoExposureMethod=true;Capture->PostProcessSettings.AutoExposureMethod=AEM_Manual;
        OK&=FloatCapture(C,TEXT("_rgb.rgba32f"));
        RGBSizes.Add(C.Name,FIntPoint(C.W,C.H));
        if(VerifyRGB) {
            FlushRenderingCommands();
            TArray<FColor> RGB;FReadSurfaceDataFlags Flags(RCM_UNorm);Flags.SetLinearToGamma(true);
            OK&=C.RT->GameThread_GetRenderTargetResource()->ReadPixels(RGB,Flags);
            RGBFiles.Add(C.Name,MoveTemp(RGB));
        }
        if(RGBOnly)continue;
        Capture->CaptureSource=SCS_SceneDepth;
        if(VerifyCulling)OK&=FloatCapture(C,TEXT("_verify_depth.rgba32f"));
        // RGB above keeps all lighting. Metric depth and BaseColor IDs do not
        // need shadow setup/rendering; their full float buffers are audited.
        Capture->ShowFlags.SetDynamicShadows(false);
        OK&=FloatCapture(C,TEXT("_depth.rgba32f"));
        OK&=FloatCapture(C,TEXT("_repeat_depth.rgba32f"));
    }
    if(!RGBOnly) {
    for(auto& S:Slots)S.C->SetMaterial(S.Slot,S.Label);
    for(auto& L:Lands){L.C->MaterialInstances=L.Labels;L.C->MarkRenderStateDirty();}
    World->SendAllEndOfFrameUpdates();FlushRenderingCommands();
    for(auto& C:Cameras) {
        auto* Capture=C.Actor->GetCaptureComponent2D();Capture->CaptureSource=SCS_BaseColor;
        Capture->ShowFlags.SetPostProcessing(false);Capture->ShowFlags.SetTonemapper(false);Capture->ShowFlags.SetFog(false);
        Capture->ShowFlags.SetAtmosphere(false);Capture->ShowFlags.SetSkyLighting(false);Capture->ShowFlags.SetBloom(false);
        Capture->ShowFlags.SetEyeAdaptation(false);Capture->ShowFlags.SetLighting(false);
        OK&=FloatCapture(C,TEXT("_semantic.rgba32f"));
        Capture->CaptureSource=SCS_SceneDepth;OK&=FloatCapture(C,TEXT("_label_depth.rgba32f"));
    }
    if(VerifyCulling) {
        // Same-state whole-image reference, using the former all-scene swaps.
        for(const auto& S:AllSlots)if(S.C->GetMaterial(S.Slot)!=S.Label)S.C->SetMaterial(S.Slot,S.Label);
        for(const auto& L:AllLands)if(L.C->MaterialInstances!=L.Labels){L.C->MaterialInstances=L.Labels;L.C->MarkRenderStateDirty();}
        World->SendAllEndOfFrameUpdates();FlushRenderingCommands();
        for(auto& C:Cameras) {
            C.Actor->GetCaptureComponent2D()->CaptureSource=SCS_BaseColor;
            OK&=FloatCapture(C,TEXT("_verify_semantic.rgba32f"));
            C.Actor->GetCaptureComponent2D()->CaptureSource=SCS_SceneDepth;
            OK&=FloatCapture(C,TEXT("_verify_label_depth.rgba32f"));
        }
        Slots=AllSlots;Lands=AllLands;
    }
    for(auto& S:Slots)S.C->SetMaterial(S.Slot,S.Old);
    for(auto& L:Lands){L.C->MaterialInstances=L.Old;L.C->MarkRenderStateDirty();}
    World->SendAllEndOfFrameUpdates();FlushRenderingCommands();
    for(auto& C:Cameras) {
        C.Actor->GetCaptureComponent2D()->CaptureSource=SCS_SceneDepth;
        OK&=FloatCapture(C,TEXT("_restored_depth.rgba32f"));
    }
    }
    // Submit the final pass before restoring material time or advancing the world.
    // The fence polling/CPU copy happens later; every validation pass is retained.
    FlushRenderingCommands();
    if(!ReuseCamera)for(auto& C:Cameras)C.Actor->Destroy();
    if(auto* Landscape=World->GetSubsystem<ULandscapeSubsystem>())
        Report->SetNumberField(TEXT("landscape_physical_material_outdated_after"),Landscape->GetOudatedPhysicalMaterialComponentsCount());
    MaterialTime->Set(OldMaterialTime);
    if(Joint) {
        OK &= TriggerFrame==GFrameCounter && TriggerWorld==World->GetTimeSeconds();
        Report->SetStringField(TEXT("joint_trigger_ns"),FString::Printf(TEXT("%llu"),(unsigned long long)Epoch));
        Report->SetNumberField(TEXT("shutter_frame"),TriggerFrame);
        Report->SetNumberField(TEXT("trigger_world_s"),TriggerWorld);
    }
    Report->SetStringField(TEXT("world_package"),World->GetOutermost()->GetName());
    Report->SetNumberField(TEXT("material_time_seconds"),StartTime);
    Report->SetStringField(TEXT("encoding"),TEXT("srgb-gbuffer-stride4-r-class-gb-source"));
    Report->SetStringField(TEXT("schema"),RGBOnly?TEXT("hercules-navigation-rgb-v1"):TEXT("hercules-render-labels-v3"));
    Report->SetBoolField(TEXT("navigation_rgb_only"),RGBOnly);Report->SetBoolField(TEXT("complete"),OK);
    Report->SetNumberField(TEXT("world_time_before"),StartTime);Report->SetNumberField(TEXT("world_time_after"),World->GetTimeSeconds());
    Report->SetStringField(TEXT("render_start_airlib_ns"),FString::Printf(TEXT("%llu"),static_cast<unsigned long long>(RenderAirLibNs)));
    Report->SetNumberField(TEXT("render_start_engine_monotonic_seconds"),RenderEngineMonotonicSeconds);
    Report->SetArrayField(TEXT("sources"),Materials.Sources);Report->SetArrayField(TEXT("unsupported_components"),Unsupported);
    Report->SetObjectField(TEXT("request"),Request.ToSharedRef());
    Report->SetStringField(TEXT("terrain_semantics"),TEXT("dominant rendered landscape paint layer; substrate, not texture micro-semantics"));
    Report->SetBoolField(TEXT("world_paused"),UGameplayStatics::IsGamePaused(World));
    Report->SetBoolField(TEXT("live_capture"),Live);
    Report->SetStringField(TEXT("depth_storage"),TEXT("r32f"));
    Report->SetStringField(TEXT("rgb_encoding"),Output->RawRGB?TEXT("bgra8"):TEXT("png"));
    Report->SetStringField(TEXT("readback_mode"),TEXT("deferred GPU fence polling"));
    Report->SetNumberField(TEXT("capture_wall_seconds"),FPlatformTime::Seconds()-WallStart);
    Report->SetNumberField(TEXT("new_material_sources"),Materials.Labels.Num()-PreviousMaterials);
    // Deep-copy JSON before crossing threads: subsequent captures can append sources.
    FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Output->ReportText));
    Deferred=true;
    CollectWhenReady(Output);
    UE_LOG(LogTemp,Display,TEXT("LABEL_SEMANTIC_CAPTURE complete=%d sources=%d"),OK,Materials.Sources.Num());
}

void CaptureSemanticSnapshot(const TArray<FString>& Args) {
    // RPC commands may run inside a render fence; render only on the next core tick.
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Args](float) {
        FString Json; TSharedPtr<FJsonObject> Request;
        bool Joint=false;
        if (Args.Num()==1 && FFileHelper::LoadFileToString(Json,*Args[0]) &&
            FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json),Request) &&
            ((Request->TryGetBoolField(TEXT("joint_navigation_shutter"),Joint) && Joint) ||
             (Request->TryGetBoolField(TEXT("local_odometry_shutter"),Joint) && Joint)))
            QueueNavigationShutter([Args](){CaptureSemanticSnapshotNow(Args);});
        else CaptureSemanticSnapshotNow(Args);
        return false;
    }));
}
