// Runtime-only collision mirrors for explicitly identified render-only stones.
// The visible source, its instance buffer, materials and assets are never edited.
#include "StreamedRockPhysics.h"
#include "RigidVegetation.h"
#include "HAL/IConsoleManager.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Policies/CondensedJsonPrintPolicy.h"
#include "Engine/World.h"
#include "Engine/StaticMesh.h"
#include "Engine/InstancedStaticMesh.h"
#include "GameFramework/Actor.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/BodyInstance.h"
#include "UObject/UObjectIterator.h"
#include "common/ClockFactory.hpp"

namespace StreamedRockPhysics {
using J=TSharedPtr<FJsonObject>;
const FName ProxyTag(TEXT("DatasetRigidGrassProxy"));
struct State {
    TWeakObjectPtr<UInstancedStaticMeshComponent> Source,Proxy;
    FString Id,Path,Mesh;
    TArray<int32> Indices;
    TArray<double> Matrices;
};
TWeakObjectPtr<UWorld> World;
TMap<TWeakObjectPtr<UInstancedStaticMeshComponent>,State> States;
TUniquePtr<IFileHandle> Journal;
FString Folder,RunId;
int64 Sequence=0,Generation=0,SyncCount=0;
bool Healthy=true;
bool SensorOnlySmallRocks=false;
double MaxSyncSeconds=0;
FDelegateHandle PreHandle,PostHandle,CleanupHandle;

bool IsSmallRock(const FString& P) {
    return P==TEXT("/Game/RuralAustralia/StaticMeshes/Rocks/Rock_S_01/SM_Rock_S_01.SM_Rock_S_01") ||
           P==TEXT("/Game/RuralAustralia/StaticMeshes/Rocks/Rock_S_02/SM_Rock_S_02.SM_Rock_S_02");
}
bool IsRock(const FString& P) {return IsSmallRock(P)||RigidVegetation::Selected(P);}
bool SmallRockSensorOnly(UWorld* W) {return SensorOnlySmallRocks&&World.Get()==W;}
void ApplySmallRockPolicy(UStaticMeshComponent* C) {
    if(!C||!SmallRockSensorOnly(C->GetWorld())||!C->GetStaticMesh()||!IsSmallRock(C->GetStaticMesh()->GetPathName()))return;
    if(C->GetCollisionEnabled()==ECollisionEnabled::QueryOnly&&C->GetCollisionResponseToChannel(ECC_Pawn)==ECR_Ignore&&
       C->GetCollisionResponseToChannel(ECC_WorldDynamic)==ECR_Ignore&&C->GetCollisionResponseToChannel(ECC_Visibility)==ECR_Block)return;
    C->SetCollisionResponseToAllChannels(ECR_Ignore);
    C->SetCollisionResponseToChannel(ECC_Visibility,ECR_Block);
    C->SetCollisionResponseToChannel(ECC_Camera,ECR_Block);
    C->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
    C->RecreatePhysicsState();
}
TArray<TSharedPtr<FJsonValue>> Vector(const FVector& V) {
    return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};
}
template<class T> bool Binary(const FString& Name,const TArray<T>& Data) {
    return FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Data.GetData()),Data.Num()*sizeof(T)),*(Folder/Name));
}
void Event(const FString& Type,J Data) {
    if(!Journal){Healthy=false;return;}
    Data->SetStringField(TEXT("type"),Type);Data->SetStringField(TEXT("run_id"),RunId);
    Data->SetNumberField(TEXT("sequence"),++Sequence);
    Data->SetNumberField(TEXT("world_seconds"),World.IsValid()?World->GetTimeSeconds():-1);
    Data->SetStringField(TEXT("airsim_timestamp_ns"),LexToString(msr::airlib::ClockFactory::get()->nowNanos()));
    Data->SetStringField(TEXT("engine_frame"),LexToString(GFrameCounter));
    Data->SetNumberField(TEXT("host_monotonic_seconds"),FPlatformTime::Seconds());
    FString Line;FJsonSerializer::Serialize(Data.ToSharedRef(),TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Line));Line+=TEXT("\n");
    FTCHARToUTF8 UTF8(*Line);Healthy=Journal->Write(reinterpret_cast<const uint8*>(UTF8.Get()),UTF8.Length())&&Journal->Flush()&&Healthy;
}
J Hit(const FHitResult& H,bool Found,UInstancedStaticMeshComponent* P,int Index) {
    auto R=MakeShared<FJsonObject>();R->SetBoolField(TEXT("hit"),Found);
    R->SetBoolField(TEXT("target_hit"),Found&&H.GetComponent()==P&&H.Item==Index);
    if(Found){R->SetStringField(TEXT("component"),H.GetComponent()?H.GetComponent()->GetPathName():TEXT(""));R->SetNumberField(TEXT("instance_index"),H.Item);R->SetArrayField(TEXT("point_cm"),Vector(H.ImpactPoint));}
    return R;
}
J Observe(const State& S,bool Probes) {
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("id"),S.Id);R->SetStringField(TEXT("source_component"),S.Path);R->SetStringField(TEXT("mesh"),S.Mesh);
    auto* C=S.Source.Get();auto* P=S.Proxy.Get();
    R->SetNumberField(TEXT("source_render_instances"),S.Indices.Num());R->SetBoolField(TEXT("source_registered"),C&&C->IsRegistered());
    R->SetStringField(TEXT("proxy_component"),P?P->GetPathName():TEXT(""));R->SetBoolField(TEXT("proxy_registered"),P&&P->IsRegistered());
    R->SetBoolField(TEXT("proxy_hidden"),P&&!P->IsVisible()&&P->bHiddenInGame);
    R->SetNumberField(TEXT("proxy_instances"),P?P->GetInstanceCount():0);
    int Valid=0,Blocking=0,SensorOnly=0;if(P)for(auto* B:P->InstanceBodies) {
        if(B&&B->IsValidBodyInstance())++Valid;
        if(B&&B->IsValidBodyInstance()&&B->GetCollisionEnabled()==ECollisionEnabled::QueryAndPhysics&&B->GetResponseToChannel(ECC_Pawn)==ECR_Block)++Blocking;
        if(B&&B->IsValidBodyInstance()&&B->GetCollisionEnabled()==ECollisionEnabled::QueryOnly&&B->GetResponseToChannel(ECC_Pawn)==ECR_Ignore&&B->GetResponseToChannel(ECC_WorldDynamic)==ECR_Ignore&&B->GetResponseToChannel(ECC_Visibility)==ECR_Block)++SensorOnly;
    }
    R->SetNumberField(TEXT("valid_bodies"),Valid);R->SetNumberField(TEXT("blocking_bodies"),Blocking);
    R->SetNumberField(TEXT("sensor_only_bodies"),SensorOnly);
    R->SetStringField(TEXT("collision_rule"),RigidVegetation::IsFallenBranch(S.Mesh)?TEXT("fallen_branch_sensor_only"):RigidVegetation::Selected(S.Mesh)?TEXT("woody_lod0_material0_exact_triangles"):SensorOnlySmallRocks?TEXT("small_rock_sensor_only"):TEXT("original_native_rock_simple_shapes"));
    if(C){R->SetBoolField(TEXT("source_visible"),C->IsVisible());R->SetBoolField(TEXT("source_hidden_in_game"),C->bHiddenInGame);R->SetNumberField(TEXT("source_collision_enabled"),int(C->GetCollisionEnabled()));}
    TArray<TSharedPtr<FJsonValue>> Queries;
    if(Probes&&P&&P->GetStaticMesh()&&P->GetStaticMesh()->GetBodySetup()) {
        TArray<FVector> Points,Normals;const auto Bounds=P->GetStaticMesh()->GetBounds();Points.Add(Bounds.Origin);
        for(const auto& E:P->GetStaticMesh()->GetBodySetup()->AggGeom.ConvexElems)if(E.VertexData.Num()) {
            FVector V=FVector::ZeroVector;for(const auto& A:E.VertexData)V+=A;V/=E.VertexData.Num();Points.Add(E.GetTransform().TransformPosition(V));
        }
        const bool Woody=RigidVegetation::LocalProbes(S.Mesh,Points,Normals);
        int N=P->GetInstanceCount();for(int k=0;k<FMath::Min(16,N);++k) {
            int Index=N==1?0:(N-1)*k/FMath::Min(15,N-1);FTransform T;P->GetInstanceTransform(Index,T,true);
            auto Q=MakeShared<FJsonObject>();Q->SetNumberField(TEXT("proxy_index"),Index);Q->SetNumberField(TEXT("source_render_index"),S.Indices[Index]);
            TArray<TSharedPtr<FJsonValue>> Rays;
            for(int j=0;j<Points.Num();++j) {
                FVector V=T.TransformPosition(Points[j]);double Span=Bounds.SphereRadius*T.GetScale3D().GetAbsMax()+100.;
                const FVector Delta=Woody?T.TransformVectorNoScale(Normals[j]).GetSafeNormal()*2.:FVector(0,0,Span);
                FVector Start=V+Delta,End=V-Delta;FHitResult H,D;
                bool Found=World->LineTraceSingleByChannel(H,Start,End,ECC_Pawn,FCollisionQueryParams(SCENE_QUERY_STAT(StreamedRockProbe),false));
                bool Direct=P->InstanceBodies.IsValidIndex(Index)&&P->InstanceBodies[Index]&&P->InstanceBodies[Index]->LineTrace(D,Start,End,false);
                auto A=MakeShared<FJsonObject>();A->SetArrayField(TEXT("start_cm"),Vector(Start));A->SetArrayField(TEXT("end_cm"),Vector(End));
                A->SetStringField(TEXT("basis"),Woody?TEXT("fixed_woody_triangle_centroid_normal"):j?TEXT("native_convex_centroid"):TEXT("aggregate_bound_control"));
                A->SetObjectField(TEXT("world_query"),Hit(H,Found,P,Index));A->SetObjectField(TEXT("body_query"),Hit(D,Direct,P,Index));Rays.Add(MakeShared<FJsonValueObject>(A));
                FHitResult Sensor,Wheel;
                bool SensorHit=World->LineTraceSingleByChannel(Sensor,Start,End,ECC_Visibility,FCollisionQueryParams(SCENE_QUERY_STAT(SmallRockSensorProbe),true));
                bool WheelHit=World->LineTraceSingleByChannel(Wheel,Start,End,ECC_WorldDynamic,FCollisionQueryParams(SCENE_QUERY_STAT(SmallRockWheelProbe),false));
                A->SetObjectField(TEXT("sensor_query"),Hit(Sensor,SensorHit,P,Index));A->SetObjectField(TEXT("wheel_query"),Hit(Wheel,WheelHit,P,Index));
            }
            Q->SetArrayField(TEXT("rays"),Rays);Queries.Add(MakeShared<FJsonValueObject>(Q));
        }
    }
    R->SetArrayField(TEXT("probes"),Queries);return R;
}
void Remove(State& S,const FString& Phase) {
    auto E=Observe(S,false);E->SetStringField(TEXT("phase"),Phase);
    if(auto* P=S.Proxy.Get()) {P->DestroyComponent();E->SetBoolField(TEXT("registered_after_destroy"),P->IsRegistered());E->SetNumberField(TEXT("bodies_after_destroy"),P->InstanceBodies.Num());}
    else {E->SetBoolField(TEXT("registered_after_destroy"),false);E->SetNumberField(TEXT("bodies_after_destroy"),0);}
    Event(TEXT("remove"),E);
}
void AppendMatrix(TArray<double>& Data,const FMatrix& M) {
    for(int row=0;row<3;++row){for(int col=0;col<3;++col)Data.Add(M.M[col][row]);Data.Add(M.M[3][row]);}
}
void Sync(UWorld* W,const FString& Phase) {
    if(!Journal||World.Get()!=W)return;
    double Start=FPlatformTime::Seconds();++SyncCount;
    TSet<TWeakObjectPtr<UInstancedStaticMeshComponent>> Present;
    // Gather before adding any proxy components to the global object registry.
    TArray<UInstancedStaticMeshComponent*> Sources;
    for(TObjectIterator<UStaticMeshComponent> It;It;++It)
        if(It->GetWorld()==W&&It->IsRegistered()) {
            if(SensorOnlySmallRocks)ApplySmallRockPolicy(*It);
            if(It->GetStaticMesh())RigidVegetation::ApplyFallenBranchPolicy(*It,It->GetStaticMesh()->GetPathName());
        }
    for(TObjectIterator<UInstancedStaticMeshComponent> It;It;++It) {
        auto* C=*It;if(C->GetWorld()!=W||!C->IsRegistered()||C->ComponentHasTag(ProxyTag)||!C->GetStaticMesh()||C->GetInstanceCount()!=0||!IsRock(C->GetStaticMesh()->GetPathName()))continue;
        Sources.Add(C);
    }
    for(auto* C:Sources) {
        if(!C->PerInstanceRenderData.IsValid())continue;
        auto Buffer=C->PerInstanceRenderData->InstanceBuffer_GameThread;if(!Buffer.IsValid()||Buffer->GetNumInstances()==0)continue;
        TArray<int32> Indices;TArray<double> Matrices;TArray<FTransform> Transforms;
        double Residual=0.;bool Valid=true;
        for(int i=0;i<Buffer->GetNumInstances();++i)if(Buffer->IsValidIndex(i)) {
            FRenderTransform Local;Buffer->GetInstanceTransform(i,Local);FMatrix M(Local.ToMatrix44f());
            if(auto* H=Cast<UHierarchicalInstancedStaticMeshComponent>(C))M.SetOrigin(M.GetOrigin()+H->TranslatedInstanceSpaceOrigin);
            M=M*C->GetComponentTransform().ToMatrixWithScale();FTransform T(M);
            if(M.ContainsNaN()||T.ContainsNaN()||FMath::Abs(M.Determinant())<1e-12){Valid=false;break;}
            auto Back=T.ToMatrixWithScale();for(int row=0;row<4;++row)for(int col=0;col<4;++col)Residual=FMath::Max(Residual,FMath::Abs(M.M[row][col]-Back.M[row][col]));
            Indices.Add(i);Transforms.Add(T);AppendMatrix(Matrices,M);
        }
        if(!Valid||Residual>.01) {Healthy=false;auto E=MakeShared<FJsonObject>();E->SetStringField(TEXT("source_component"),C->GetPathName());E->SetStringField(TEXT("reason"),TEXT("invalid or unrepresentable instance matrix"));Event(TEXT("error"),E);continue;}
        if(Indices.IsEmpty())continue;
        TWeakObjectPtr<UInstancedStaticMeshComponent> Key(C);Present.Add(Key);auto* Old=States.Find(Key);
        if(Old&&Old->Matrices==Matrices&&Old->Indices==Indices&&Old->Mesh==C->GetStaticMesh()->GetPathName()&&Old->Proxy.IsValid())continue;
        if(Old){Remove(*Old,Phase+TEXT(":replace"));States.Remove(Key);}
        auto* CollisionMesh=RigidVegetation::CollisionMesh(C->GetStaticMesh());auto* Body=CollisionMesh?CollisionMesh->GetBodySetup():nullptr;if(!Body||(!Body->AggGeom.GetElementCount()&&Body->CollisionTraceFlag!=CTF_UseComplexAsSimple)){Healthy=false;continue;}
        State S;S.Source=C;S.Id=FString::Printf(TEXT("generation_%08lld"),++Generation);S.Path=C->GetPathName();S.Mesh=C->GetStaticMesh()->GetPathName();S.Indices=Indices;S.Matrices=Matrices;
        auto* P=NewObject<UInstancedStaticMeshComponent>(C->GetOwner(),NAME_None,RF_Transient);
        P->ComponentTags.Add(ProxyTag);P->SetMobility(EComponentMobility::Static);P->SetStaticMesh(CollisionMesh);
        P->SetVisibility(false);P->SetHiddenInGame(true);P->SetCastShadow(false);P->SetRenderInMainPass(false);P->SetCanEverAffectNavigation(false);
        P->SetGenerateOverlapEvents(false);P->SetCollisionObjectType(ECC_WorldStatic);P->SetCollisionResponseToAllChannels(ECR_Block);P->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
        if(SensorOnlySmallRocks&&IsSmallRock(S.Mesh)) {
            P->SetCollisionResponseToAllChannels(ECR_Ignore);P->SetCollisionResponseToChannel(ECC_Visibility,ECR_Block);P->SetCollisionResponseToChannel(ECC_Camera,ECR_Block);
            P->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
        }
        RigidVegetation::ApplyFallenBranchPolicy(P,S.Mesh);
        P->SetWorldTransform(FTransform::Identity);C->GetOwner()->AddInstanceComponent(P);
        for(const auto& T:Transforms)P->AddInstance(T,true);
        P->RegisterComponentWithWorld(W);S.Proxy=P;
        TArray<double> Actual;double WorldResidual=0;
        for(int i=0;i<P->GetInstanceCount();++i){FTransform T;P->GetInstanceTransform(i,T,true);AppendMatrix(Actual,T.ToMatrixWithScale());}
        if(Actual.Num()!=Matrices.Num())Healthy=false;
        else for(int i=0;i<Actual.Num();++i)WorldResidual=FMath::Max(WorldResidual,FMath::Abs(Actual[i]-Matrices[i]));
        auto E=Observe(S,true);E->SetStringField(TEXT("phase"),Phase);E->SetNumberField(TEXT("max_matrix_residual_cm"),WorldResidual);
        const FString Stem=TEXT("geometry/")+S.Id;
        bool Written=Binary(Stem+TEXT("_source_world.f64"),Matrices)&&Binary(Stem+TEXT("_proxy_world.f64"),Actual)&&Binary(Stem+TEXT("_render_index.i32"),Indices);
        Healthy=Written&&WorldResidual<=.01&&P->InstanceBodies.Num()==Indices.Num()&&Healthy;
        E->SetStringField(TEXT("source_world_file"),Stem+TEXT("_source_world.f64"));E->SetStringField(TEXT("proxy_world_file"),Stem+TEXT("_proxy_world.f64"));E->SetStringField(TEXT("render_index_file"),Stem+TEXT("_render_index.i32"));
        Event(TEXT("upsert"),E);States.Add(Key,MoveTemp(S));
    }
    for(auto It=States.CreateIterator();It;++It)if(!Present.Contains(It.Key())){Remove(It.Value(),Phase);It.RemoveCurrent();}
    MaxSyncSeconds=FMath::Max(MaxSyncSeconds,FPlatformTime::Seconds()-Start);
}
J Status(bool Probes) {
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("schema"),TEXT("streamed-rock-state-v1"));R->SetStringField(TEXT("run_id"),RunId);
    R->SetBoolField(TEXT("active"),Journal.IsValid());R->SetBoolField(TEXT("healthy"),Healthy);R->SetNumberField(TEXT("sequence"),Sequence);
    R->SetNumberField(TEXT("sync_count"),SyncCount);R->SetNumberField(TEXT("max_sync_seconds"),MaxSyncSeconds);
    R->SetStringField(TEXT("journal"),Folder/TEXT("events.jsonl"));TArray<TSharedPtr<FJsonValue>> Items;
    R->SetStringField(TEXT("small_rock_collision_policy"),SensorOnlySmallRocks?TEXT("sensor_only"):TEXT("rigid"));
    R->SetStringField(TEXT("fallen_branch_collision_policy"),TEXT("sensor_only"));
    for(const auto& S:States)Items.Add(MakeShared<FJsonValueObject>(Observe(S.Value,Probes)));R->SetArrayField(TEXT("states"),Items);return R;
}
TSharedPtr<FJsonObject> Checkpoint(UWorld* W,const FString& Capture) {
    if(!Journal||World.Get()!=W){auto R=MakeShared<FJsonObject>();R->SetBoolField(TEXT("active"),false);return R;}
    Sync(W,TEXT("before_semantic_capture"));auto R=Status(false);R->SetStringField(TEXT("capture"),Capture);
    Event(TEXT("capture_checkpoint"),R);R->SetNumberField(TEXT("sequence"),Sequence);R->SetBoolField(TEXT("healthy"),Healthy);return R;
}
void Stop(const FString& Reason) {
    if(!Journal)return;
    auto E=Status(true);E->SetStringField(TEXT("reason"),Reason);Event(TEXT("end"),E);Journal.Reset();
    FWorldDelegates::OnWorldPreActorTick.Remove(PreHandle);FWorldDelegates::OnWorldPostActorTick.Remove(PostHandle);FWorldDelegates::OnWorldCleanup.Remove(CleanupHandle);
    for(auto& S:States)if(auto* P=S.Value.Proxy.Get())P->DestroyComponent();States.Empty();World.Reset();
}
void Run(const TArray<FString>& Args) {
    if(Args.Num()!=1)return;FString Text;J Request;
    if(!FFileHelper::LoadFileToString(Text,*Args[0])||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Request)||!Request.IsValid())return;
    if(Request->GetStringField(TEXT("schema"))!=TEXT("streamed-rock-request-v1"))return;
    const FString Op=Request->GetStringField(TEXT("operation")),Response=Request->GetStringField(TEXT("response"));
    if(IFileManager::Get().FileExists(*Response))return;
    UWorld* W=nullptr;for(TObjectIterator<UWorld> It;It;++It)if(It->WorldType==EWorldType::Game||It->WorldType==EWorldType::PIE){W=*It;break;}
    if(!W||W->GetOutermost()->GetName()!=Request->GetStringField(TEXT("expected_map")))return;
    if(Op==TEXT("start")) {
        if(Journal)return;Folder=Request->GetStringField(TEXT("folder"));RunId=Request->GetStringField(TEXT("run_id"));
        if(Folder.IsEmpty()||RunId.IsEmpty()||IFileManager::Get().FileExists(*(Folder/TEXT("events.jsonl"))))return;
        IFileManager::Get().MakeDirectory(*(Folder/TEXT("geometry")),true);Journal.Reset(FPlatformFileManager::Get().GetPlatformFile().OpenWrite(*(Folder/TEXT("events.jsonl"))));
        World=W;Healthy=Journal.IsValid();Sequence=Generation=SyncCount=0;MaxSyncSeconds=0;
        FString Policy=TEXT("rigid");Request->TryGetStringField(TEXT("small_rock_collision_policy"),Policy);
        SensorOnlySmallRocks=Policy==TEXT("sensor_only");
        auto Begin=MakeShared<FJsonObject>();Begin->SetStringField(TEXT("small_rock_collision_policy"),Policy);Event(TEXT("begin"),Begin);
        PreHandle=FWorldDelegates::OnWorldPreActorTick.AddLambda([](UWorld* A,ELevelTick,float){Sync(A,TEXT("pre_actor_tick"));});
        PostHandle=FWorldDelegates::OnWorldPostActorTick.AddLambda([](UWorld* A,ELevelTick,float){Sync(A,TEXT("post_actor_tick"));});
        CleanupHandle=FWorldDelegates::OnWorldCleanup.AddLambda([](UWorld* A,bool,bool){if(World.Get()==A)Stop(TEXT("world_cleanup"));});
    } else if(RunId!=Request->GetStringField(TEXT("run_id"))||World.Get()!=W)return;
    Sync(W,TEXT("command:" )+Op);auto R=Status(true);R->SetStringField(TEXT("operation"),Op);
    Event(TEXT("observation"),R);
    if(Op==TEXT("stop"))Stop(TEXT("requested_stop"));
    R->SetBoolField(TEXT("healthy"),Healthy);R->SetNumberField(TEXT("sequence"),Sequence);
    FJsonSerializer::Serialize(R.ToSharedRef(),TJsonWriterFactory<>::Create(&Text));
    if(FFileHelper::SaveStringToFile(Text,*(Response+TEXT(".part"))))IFileManager::Get().Move(*Response,*(Response+TEXT(".part")));
}
FAutoConsoleCommand Command(TEXT("LabelAudit.StreamedRocks"),TEXT("Track and repair exact render-only rigid rocks; JSON request"),FConsoleCommandWithArgsDelegate::CreateStatic(&Run));
}
