// Read-only access to instances that LandscapeGrass omits from PerInstanceSMData.
#include "CoreMinimal.h"
#include "SemanticCapture.h"
#include "ControlledScene.h"
#include "FenceRemoval.h"
#include "Modules/ModuleManager.h"
#include "HAL/IConsoleManager.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "LandscapeComponent.h"
#include "Engine/InstancedStaticMesh.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/AggregateGeom.h"
#include "UObject/UObjectIterator.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"

static TArray<TSharedPtr<FJsonValue>> LabelVector(const FVector& V) {
    return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};
}

static TSharedRef<FJsonObject> LabelTransform(const FTransform& T) {
    auto O=MakeShared<FJsonObject>();
    O->SetArrayField(TEXT("position_cm"),LabelVector(T.GetLocation()));
    O->SetArrayField(TEXT("scale"),LabelVector(T.GetScale3D()));
    const FQuat Q=T.GetRotation();
    O->SetArrayField(TEXT("quaternion_xyzw"),{MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),
        MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)});
    return O;
}

static TSharedRef<FJsonObject> LabelBody(const UBodySetup* Body) {
    auto Out=MakeShared<FJsonObject>();
    if(!Body) {Out->SetBoolField(TEXT("available"),false);return Out;}
    Out->SetBoolField(TEXT("available"),true);
    Out->SetNumberField(TEXT("collision_trace_flag"),int(Body->CollisionTraceFlag));
    TArray<TSharedPtr<FJsonValue>> Shapes;
    for(const FKSphereElem& E:Body->AggGeom.SphereElems) {
        auto S=MakeShared<FJsonObject>();S->SetStringField(TEXT("kind"),TEXT("sphere"));
        S->SetArrayField(TEXT("center_cm"),LabelVector(E.Center));S->SetNumberField(TEXT("radius_cm"),E.Radius);
        Shapes.Add(MakeShared<FJsonValueObject>(S));
    }
    for(const FKBoxElem& E:Body->AggGeom.BoxElems) {
        auto S=MakeShared<FJsonObject>();S->SetStringField(TEXT("kind"),TEXT("box"));
        S->SetArrayField(TEXT("center_cm"),LabelVector(E.Center));S->SetArrayField(TEXT("size_cm"),LabelVector(FVector(E.X,E.Y,E.Z)));
        S->SetArrayField(TEXT("rotation_degrees"),LabelVector(FVector(E.Rotation.Pitch,E.Rotation.Yaw,E.Rotation.Roll)));
        Shapes.Add(MakeShared<FJsonValueObject>(S));
    }
    for(const FKSphylElem& E:Body->AggGeom.SphylElems) {
        auto S=MakeShared<FJsonObject>();S->SetStringField(TEXT("kind"),TEXT("capsule"));
        S->SetArrayField(TEXT("center_cm"),LabelVector(E.Center));S->SetNumberField(TEXT("radius_cm"),E.Radius);
        S->SetNumberField(TEXT("length_cm"),E.Length);
        S->SetArrayField(TEXT("rotation_degrees"),LabelVector(FVector(E.Rotation.Pitch,E.Rotation.Yaw,E.Rotation.Roll)));
        Shapes.Add(MakeShared<FJsonValueObject>(S));
    }
    for(const FKConvexElem& E:Body->AggGeom.ConvexElems) {
        auto S=MakeShared<FJsonObject>();S->SetStringField(TEXT("kind"),TEXT("convex"));
        TArray<TSharedPtr<FJsonValue>> Vertices;
        for(const FVector& V:E.VertexData) Vertices.Add(MakeShared<FJsonValueArray>(LabelVector(V)));
        S->SetArrayField(TEXT("vertices_cm"),Vertices);
        Shapes.Add(MakeShared<FJsonValueObject>(S));
    }
    Out->SetArrayField(TEXT("simple_shapes"),Shapes);
    Out->SetBoolField(TEXT("complex_triangle_geometry_exported"),false);
    return Out;
}

static void DumpRuntimeCollision(const TArray<FString>& Args) {
    if(Args.Num()<1 || Args.Num()>2) return;
    UWorld* World=nullptr;
    for(TObjectIterator<UWorld> It;It;++It) {
        if(It->WorldType==EWorldType::Game || It->WorldType==EWorldType::PIE) {World=*It;break;}
    }
    if(!World) {UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_COLLISION_EXPORT: no game world"));return;}
    auto Root=MakeShared<FJsonObject>();
    Root->SetStringField(TEXT("schema"),Args.Num()==2?TEXT("hercules-runtime-render-collision-v2"):TEXT("hercules-runtime-render-collision-v1"));
    if(Args.Num()==2) Root->SetStringField(TEXT("run_id"),Args[1]);
    Root->SetStringField(TEXT("world_package"),World->GetOutermost()->GetName());
    Root->SetNumberField(TEXT("world_time_seconds"),World->GetTimeSeconds());
    Root->SetStringField(TEXT("units"),TEXT("UE world centimetres; local body shapes with instance transform"));
    TArray<TSharedPtr<FJsonValue>> Render,Collision,Unsupported;
    for(TObjectIterator<UStaticMeshComponent> It;It;++It) {
        UStaticMeshComponent* C=*It;
        if(C->GetWorld()!=World || !C->IsRegistered() || !C->GetStaticMesh()) continue;
        UStaticMesh* Mesh=C->GetStaticMesh();
        const auto* Instanced=Cast<UInstancedStaticMeshComponent>(C);
        int Count=Instanced?Instanced->GetInstanceCount():1;
        for(int Index=0;Index<Count;++Index) {
            FTransform T=C->GetComponentTransform();
            if(Instanced && !Instanced->GetInstanceTransform(Index,T,true)) continue;
            auto Common=MakeShared<FJsonObject>();
            Common->SetStringField(TEXT("actor"),C->GetOwner()?C->GetOwner()->GetPathName():TEXT(""));
            Common->SetStringField(TEXT("component"),C->GetPathName());
            Common->SetStringField(TEXT("mesh"),Mesh->GetPathName());
            Common->SetNumberField(TEXT("instance_index"),Index);
            Common->SetObjectField(TEXT("transform"),LabelTransform(T));
            Render.Add(MakeShared<FJsonValueObject>(Common));
            auto Physical=MakeShared<FJsonObject>();
            Physical->SetStringField(TEXT("component"),C->GetPathName());
            Physical->SetNumberField(TEXT("instance_index"),Index);
            Physical->SetStringField(TEXT("collision_profile"),C->GetCollisionProfileName().ToString());
            Physical->SetNumberField(TEXT("collision_enabled"),int(C->GetCollisionEnabled()));
            Physical->SetNumberField(TEXT("pawn_response"),int(C->GetCollisionResponseToChannel(ECC_Pawn)));
            Physical->SetObjectField(TEXT("shape_local"),LabelBody(Mesh->GetBodySetup()));
            Physical->SetObjectField(TEXT("transform"),LabelTransform(T));
            Collision.Add(MakeShared<FJsonValueObject>(Physical));
            const UBodySetup* Body=Mesh->GetBodySetup();
            if(!Body || (Body->AggGeom.SphereElems.Num()+Body->AggGeom.BoxElems.Num()+
                Body->AggGeom.SphylElems.Num()+Body->AggGeom.ConvexElems.Num())==0 ||
                Body->CollisionTraceFlag==CTF_UseComplexAsSimple) {
                auto Missing=MakeShared<FJsonObject>();
                Missing->SetStringField(TEXT("component"),C->GetPathName());
                Missing->SetNumberField(TEXT("instance_index"),Index);
                Missing->SetStringField(TEXT("reason"),!Body?TEXT("no_body_setup"):
                    Body->CollisionTraceFlag==CTF_UseComplexAsSimple?TEXT("complex_triangle_geometry_not_exported"):
                    TEXT("no_simple_shape"));
                Unsupported.Add(MakeShared<FJsonValueObject>(Missing));
            }
        }
    }
    for(TObjectIterator<USkeletalMeshComponent> It;It;++It) {
        USkeletalMeshComponent* C=*It;
        if(C->GetWorld()!=World || !C->IsRegistered()) continue;
        auto Missing=MakeShared<FJsonObject>();
        Missing->SetStringField(TEXT("component"),C->GetPathName());
        Missing->SetStringField(TEXT("class"),TEXT("skeletal_mesh"));
        Missing->SetStringField(TEXT("reason"),TEXT("physics_asset_shapes_not_exported"));
        Unsupported.Add(MakeShared<FJsonValueObject>(Missing));
    }
    for(TObjectIterator<ULandscapeComponent> It;It;++It) {
        ULandscapeComponent* C=*It;
        if(C->GetWorld()!=World || !C->IsRegistered()) continue;
        auto Missing=MakeShared<FJsonObject>();
        Missing->SetStringField(TEXT("component"),C->GetPathName());
        Missing->SetStringField(TEXT("class"),TEXT("landscape"));
        Missing->SetStringField(TEXT("reason"),TEXT("heightfield_support_query_not_exported"));
        Unsupported.Add(MakeShared<FJsonValueObject>(Missing));
    }
    Root->SetArrayField(TEXT("render_instances"),Render);
    Root->SetArrayField(TEXT("collision_instances"),Collision);
    Root->SetArrayField(TEXT("unsupported_collision_instances"),Unsupported);
    Root->SetStringField(TEXT("unsupported_component_types"),TEXT("skeletal meshes and landscapes listed; dynamic actors still outside this static-mesh exporter"));
    Root->SetStringField(TEXT("support_surface"),TEXT("not exported by this command; terrain must be checked independently"));
    FString Text;
    FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text));
    const FString Temporary=Args[0]+TEXT(".part");
    if(!FFileHelper::SaveStringToFile(Text,*Temporary) || !IFileManager::Get().Move(*Args[0],*Temporary)) {
        UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_COLLISION_EXPORT: write failed %s"),*Args[0]);
    } else {
        UE_LOG(LogTemp,Display,TEXT("LABEL_RUNTIME_COLLISION_EXPORT: %d render / %d collision entries"),Render.Num(),Collision.Num());
    }
}

static bool LabelReadVector(const TArray<TSharedPtr<FJsonValue>>& Values,FVector& Out) {
    if(Values.Num()!=3) return false;
    Out=FVector(Values[0]->AsNumber(),Values[1]->AsNumber(),Values[2]->AsNumber());
    return FMath::IsFinite(Out.X) && FMath::IsFinite(Out.Y) && FMath::IsFinite(Out.Z);
}

// Raw UE collision/support observations. The caller supplies candidate poses;
// this command does not fit an envelope, decide safe/danger or read a map label.
static void QueryRuntimeCollision(const TArray<FString>& Args) {
    if(Args.Num()!=2) return;
    UWorld* World=nullptr;
    for(TObjectIterator<UWorld> It;It;++It) {
        if(It->WorldType==EWorldType::Game || It->WorldType==EWorldType::PIE) {World=*It;break;}
    }
    if(!World) {UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_QUERY: no game world"));return;}
    FString Input;
    if(!FFileHelper::LoadFileToString(Input,*Args[0])) {
        UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_QUERY: request missing %s"),*Args[0]);return;
    }
    TSharedPtr<FJsonObject> Request;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Input),Request) || !Request.IsValid() ||
        Request->GetStringField(TEXT("schema"))!=TEXT("hercules-static-query-request-v1") ||
        Request->GetStringField(TEXT("run_id")).IsEmpty() ||
        !Request->HasTypedField<EJson::Array>(TEXT("queries")) ||
        !Request->HasTypedField<EJson::Array>(TEXT("ignored_actor_paths"))) {
        UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_QUERY: request schema invalid"));return;
    }
    auto Output=MakeShared<FJsonObject>();
    Output->SetStringField(TEXT("schema"),TEXT("hercules-static-query-result-v1"));
    Output->SetStringField(TEXT("run_id"),Request->GetStringField(TEXT("run_id")));
    Output->SetStringField(TEXT("world_package"),World->GetOutermost()->GetName());
    Output->SetNumberField(TEXT("world_time_seconds"),World->GetTimeSeconds());
    Output->SetStringField(TEXT("collision_channel"),TEXT("ECC_Pawn simple collision"));
    TArray<TSharedPtr<FJsonValue>> Rows;
    for(const TSharedPtr<FJsonValue>& Value:Request->GetArrayField(TEXT("queries"))) {
        const auto Query=Value->AsObject();
        if(!Query.IsValid()) continue;
        FVector Center,Half;
        if(!LabelReadVector(Query->GetArrayField(TEXT("center_cm")),Center) ||
           !LabelReadVector(Query->GetArrayField(TEXT("body_half_extents_cm")),Half) ||
           Half.GetMin()<=0 || Query->GetStringField(TEXT("query_id")).IsEmpty()) {
            UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_QUERY: invalid query vector or ID"));return;
        }
        const FQuat Rotation(FVector::UpVector,FMath::DegreesToRadians(Query->GetNumberField(TEXT("yaw_deg"))));
        FCollisionQueryParams Params(SCENE_QUERY_STAT(LabelRuntimeQuery),false);
        for(const TSharedPtr<FJsonValue>& Ignore:Request->GetArrayField(TEXT("ignored_actor_paths"))) {
            const FString Name=Ignore->AsString();
            for(TActorIterator<AActor> Actor(World);Actor;++Actor) {
                if(Actor->GetPathName()==Name) Params.AddIgnoredActor(*Actor);
            }
        }
        TArray<FOverlapResult> Overlaps;
        const bool Any=World->OverlapMultiByChannel(Overlaps,Center,Rotation,ECC_Pawn,
            FCollisionShape::MakeBox(Half),Params);
        auto Row=MakeShared<FJsonObject>();
        Row->SetStringField(TEXT("query_id"),Query->GetStringField(TEXT("query_id")));
        Row->SetArrayField(TEXT("center_cm"),LabelVector(Center));
        Row->SetBoolField(TEXT("body_overlap"),Any);
        TArray<TSharedPtr<FJsonValue>> Components;
        for(const FOverlapResult& Overlap:Overlaps) {
            if(Overlap.Component.IsValid()) Components.Add(MakeShared<FJsonValueString>(Overlap.Component->GetPathName()));
        }
        Row->SetArrayField(TEXT("body_overlap_components"),Components);
        TArray<TSharedPtr<FJsonValue>> Support;
        const double Up=Query->GetNumberField(TEXT("trace_up_cm"));
        const double Down=Query->GetNumberField(TEXT("trace_down_cm"));
        if(!FMath::IsFinite(Up) || !FMath::IsFinite(Down) || Up<=0 || Down<=0 ||
           Query->GetArrayField(TEXT("wheel_offsets_cm")).Num()!=4) {
            UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_QUERY: invalid support query bounds"));return;
        }
        for(const TSharedPtr<FJsonValue>& Wheel:Query->GetArrayField(TEXT("wheel_offsets_cm"))) {
            FVector Offset;
            if(!LabelReadVector(Wheel->AsArray(),Offset)) {
                UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_QUERY: invalid wheel offset"));return;
            }
            const FVector WheelCenter=Center+Rotation.RotateVector(Offset);
            FHitResult Hit;
            const bool Found=World->LineTraceSingleByChannel(Hit,WheelCenter+FVector(0,0,Up),
                WheelCenter-FVector(0,0,Down),ECC_Pawn,Params);
            auto S=MakeShared<FJsonObject>();
            S->SetBoolField(TEXT("hit"),Found);
            S->SetArrayField(TEXT("wheel_center_cm"),LabelVector(WheelCenter));
            if(Found) {
                S->SetArrayField(TEXT("impact_point_cm"),LabelVector(Hit.ImpactPoint));
                S->SetArrayField(TEXT("impact_normal"),LabelVector(Hit.ImpactNormal));
                S->SetStringField(TEXT("component"),Hit.GetComponent()?Hit.GetComponent()->GetPathName():TEXT(""));
                S->SetStringField(TEXT("actor"),Hit.GetActor()?Hit.GetActor()->GetPathName():TEXT(""));
            }
            Support.Add(MakeShared<FJsonValueObject>(S));
        }
        Row->SetArrayField(TEXT("wheel_support_queries"),Support);
        Rows.Add(MakeShared<FJsonValueObject>(Row));
    }
    Output->SetArrayField(TEXT("queries"),Rows);
    FString Text;
    FJsonSerializer::Serialize(Output,TJsonWriterFactory<>::Create(&Text));
    if(!FFileHelper::SaveStringToFile(Text,*Args[1])) {
        UE_LOG(LogTemp,Error,TEXT("LABEL_RUNTIME_QUERY: write failed %s"),*Args[1]);
    } else {
        UE_LOG(LogTemp,Display,TEXT("LABEL_RUNTIME_QUERY: wrote %d queries"),Rows.Num());
    }
}

class FRuntimeLabelExport : public IModuleInterface {
    IConsoleObject* Command=nullptr;
    IConsoleObject* CaptureCommand=nullptr;
    IConsoleObject* RuntimeCollisionCommand=nullptr;
    IConsoleObject* RuntimeQueryCommand=nullptr;
    IConsoleObject* ControlledCommand=nullptr;
public:
    virtual void StartupModule() override {
        StartFenceRemoval();
        ControlledCommand=IConsoleManager::Get().RegisterConsoleCommand(TEXT("LabelAudit.ControlledScene"),TEXT("Transient fixtures and raw physics observations; request and output JSON"),FConsoleCommandWithArgsDelegate::CreateStatic(&ControlledSceneCommand),ECVF_Default);
        CaptureCommand=IConsoleManager::Get().RegisterConsoleCommand(TEXT("LabelAudit.Capture"),TEXT("Paused same-state RGB/depth/material labels; argument: request JSON"),FConsoleCommandWithArgsDelegate::CreateStatic(&CaptureSemanticSnapshot),ECVF_Default);
        RuntimeCollisionCommand=IConsoleManager::Get().RegisterConsoleCommand(TEXT("LabelAudit.DumpRuntimeCollision"),
            TEXT("Write game-world render instances and simple collision shapes to JSON; argument: output filename"),
            FConsoleCommandWithArgsDelegate::CreateStatic(&DumpRuntimeCollision),ECVF_Default);
        RuntimeQueryCommand=IConsoleManager::Get().RegisterConsoleCommand(TEXT("LabelAudit.QueryRuntimeCollision"),
            TEXT("Read request JSON and export UE body overlaps and wheel support line traces"),
            FConsoleCommandWithArgsDelegate::CreateStatic(&QueryRuntimeCollision),ECVF_Default);
        Command=IConsoleManager::Get().RegisterConsoleCommand(TEXT("LabelAudit.DumpRenderInstances"),
            TEXT("Write PIE render-buffer transforms to JSON; argument: output filename"),
            FConsoleCommandWithArgsDelegate::CreateLambda([](const TArray<FString>& Args) {
                if(Args.Num()!=1) return;
                TSharedRef<FJsonObject> Root=MakeShared<FJsonObject>();
                int Total=0;
                for(TObjectIterator<UHierarchicalInstancedStaticMeshComponent> It;It;++It) {
                    auto* C=*It;
                    if(!C->GetWorld() || C->GetWorld()->WorldType!=EWorldType::PIE || !C->GetStaticMesh() ||
                       C->GetInstanceCount()!=0 || !C->PerInstanceRenderData.IsValid()) continue;
                    auto Data=C->PerInstanceRenderData->InstanceBuffer_GameThread;
                    if(!Data.IsValid()) continue;
                    TArray<TSharedPtr<FJsonValue>> Instances;
                    for(int i=0;i<Data->GetNumInstances();++i) {
                        if(!Data->IsValidIndex(i)) continue;
                        FRenderTransform Local;
                        Data->GetInstanceTransform(i,Local);
                        FMatrix Matrix=FMatrix(Local.ToMatrix44f());
                        Matrix.SetOrigin(Matrix.GetOrigin()+C->TranslatedInstanceSpaceOrigin);
                        Matrix=Matrix*C->GetComponentTransform().ToMatrixWithScale();
                        TArray<TSharedPtr<FJsonValue>> Values;
                        for(int row=0;row<3;++row) {
                            for(int col=0;col<3;++col) Values.Add(MakeShared<FJsonValueNumber>(Matrix.M[col][row]));
                            Values.Add(MakeShared<FJsonValueNumber>(Matrix.M[3][row]));
                        }
                        Instances.Add(MakeShared<FJsonValueArray>(Values));
                    }
                    Total+=Instances.Num();
                    Root->SetArrayField(C->GetPathName(),Instances);
                }
                FString Text;
                FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text));
                FFileHelper::SaveStringToFile(Text,*Args[0]);
                UE_LOG(LogTemp,Display,TEXT("LABEL_RENDER_BUFFER_EXPORT: %d instances"),Total);
            }),ECVF_Default);
    }
    virtual void ShutdownModule() override {
        StopFenceRemoval();
        if(ControlledCommand) IConsoleManager::Get().UnregisterConsoleObject(ControlledCommand);
        if(CaptureCommand) IConsoleManager::Get().UnregisterConsoleObject(CaptureCommand);
        if(RuntimeCollisionCommand) IConsoleManager::Get().UnregisterConsoleObject(RuntimeCollisionCommand);
        if(RuntimeQueryCommand) IConsoleManager::Get().UnregisterConsoleObject(RuntimeQueryCommand);
        if(Command) IConsoleManager::Get().UnregisterConsoleObject(Command);
    }
};
IMPLEMENT_MODULE(FRuntimeLabelExport, RuntimeLabelExport)
