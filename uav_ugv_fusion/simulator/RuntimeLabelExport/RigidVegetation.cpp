// Exact static woody LOD sections only. Visible source assets are never edited.
#include "RigidVegetation.h"
#include "Engine/World.h"
#include "Engine/StaticMesh.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "StaticMeshResources.h"
#include "Engine/InstancedStaticMesh.h"
#include "StaticMeshAttributes.h"
#include "MeshDescription.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/BodyInstance.h"
#include "UObject/UObjectIterator.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/IConsoleManager.h"
#include "Misc/FileHelper.h"

namespace RigidVegetation {
using J=TSharedPtr<FJsonObject>;using A=TArray<TSharedPtr<FJsonValue>>;
const FName Tag(TEXT("DatasetRigidVegetationProxy"));
struct State {TWeakObjectPtr<UInstancedStaticMeshComponent> Source,Proxy;FString Path,Mesh;TArray<FTransform> Transforms;};
struct Geometry {TObjectPtr<UStaticMesh> Mesh;TArray<FVector> Points,Normals;J Json;};
TArray<State> States;TWeakObjectPtr<UWorld> World;FString RunId;bool Ready=false;
TMap<UStaticMesh*,Geometry> Cache;
A Vec(const FVector& V){return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};}
A Matrix(const FTransform& T){A R;auto M=T.ToMatrixWithScale();for(int i=0;i<3;++i){for(int j=0;j<3;++j)R.Add(MakeShared<FJsonValueNumber>(M.M[j][i]));R.Add(MakeShared<FJsonValueNumber>(M.M[3][i]));}return R;}
bool Selected(const FString& M){return M==TEXT("/Game/RuralAustralia/StaticMeshes/Vegetation/GrassTree_01/SM_GrassTree_03.SM_GrassTree_03")||M==TEXT("/Game/RuralAustralia/Scatter/SM_Scatter_02_B.SM_Scatter_02_B")||M==TEXT("/Game/RuralAustralia/Scatter/SM_Scatter_02_C.SM_Scatter_02_C");}
bool IsFallenBranch(const FString& M) {
    return M==TEXT("/Game/RuralAustralia/Scatter/SM_Scatter_02_B.SM_Scatter_02_B") ||
           M==TEXT("/Game/RuralAustralia/Scatter/SM_Scatter_02_C.SM_Scatter_02_C");
}
void ApplyFallenBranchPolicy(UStaticMeshComponent* C,const FString& SourceMesh) {
    // User 2026-10-04: these fallen twig assets must not stop the UGV.
    // Keep the exact sensor surface and visible mesh, not a material fracture model.
    if(!C||!IsFallenBranch(SourceMesh)||C->GetCollisionEnabled()==ECollisionEnabled::NoCollision)return;
    if(C->GetCollisionEnabled()==ECollisionEnabled::QueryOnly&&
       C->GetCollisionResponseToChannel(ECC_Pawn)==ECR_Ignore&&
       C->GetCollisionResponseToChannel(ECC_WorldDynamic)==ECR_Ignore&&
       C->GetCollisionResponseToChannel(ECC_Visibility)==ECR_Block)return;
    C->SetCollisionResponseToAllChannels(ECR_Ignore);
    C->SetCollisionResponseToChannel(ECC_Visibility,ECR_Block);
    C->SetCollisionResponseToChannel(ECC_Camera,ECR_Block);
    C->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
}
Geometry Build(UStaticMesh* Source,UObject* Outer) {
    if(auto* Existing=Cache.Find(Source))if(IsValid(Existing->Mesh.Get()))return *Existing;
    Geometry G;G.Json=MakeShared<FJsonObject>();G.Json->SetStringField(TEXT("source_mesh"),Source->GetPathName());
    const auto& L=Source->GetLODForExport(0);auto Idx=L.IndexBuffer.GetArrayView();
    FMeshDescription D;FStaticMeshAttributes At(D);At.Register();
    auto Position=At.GetVertexPositions();auto UV=At.GetVertexInstanceUVs();UV.SetNumChannels(1);
    auto Group=D.CreatePolygonGroup();At.GetPolygonGroupMaterialSlotNames()[Group]=TEXT("RigidSection0");
    A Vertices,Triangles;TMap<int,FVertexID> Remap;TArray<FVector> AllPoints,AllNormals;
    for(const auto& S:L.Sections)if(S.MaterialIndex==0)for(uint32 i=0;i<S.NumTriangles;++i) {
        TArray<FVertexInstanceID> Corners;A Face;FVector P[3];
        for(int k=0;k<3;++k){int Index=Idx[S.FirstIndex+3*i+k];P[k]=FVector(L.VertexBuffers.PositionVertexBuffer.VertexPosition(Index));
            if(!Remap.Contains(Index)){auto V=D.CreateVertex();Remap.Add(Index,V);Position[V]=FVector3f(P[k]);Vertices.Add(MakeShared<FJsonValueArray>(Vec(P[k])));}
            auto VI=D.CreateVertexInstance(Remap[Index]);UV.Set(VI,0,FVector2f::ZeroVector);Corners.Add(VI);Face.Add(MakeShared<FJsonValueNumber>(Remap[Index].GetValue()));}
        const FVector N=FVector::CrossProduct(P[1]-P[0],P[2]-P[0]).GetSafeNormal();
        D.CreateTriangle(Group,Corners);Triangles.Add(MakeShared<FJsonValueArray>(Face));AllPoints.Add((P[0]+P[1]+P[2])/3.);AllNormals.Add(N);
    }
    if(AllPoints.IsEmpty())return G;
    for(int k=0;k<FMath::Min(8,AllPoints.Num());++k){int i=(AllPoints.Num()-1)*k/FMath::Min(7,AllPoints.Num()-1);G.Points.Add(AllPoints[i]);G.Normals.Add(AllNormals[i]);}
    auto* Mesh=NewObject<UStaticMesh>(Outer,NAME_None,RF_Transient);Mesh->GetStaticMaterials().Add(FStaticMaterial());Mesh->bAllowCPUAccess=true;
    UStaticMesh::FBuildMeshDescriptionsParams P;P.bFastBuild=true;P.bBuildSimpleCollision=false;P.bAllowCpuAccess=true;P.bMarkPackageDirty=false;
    Mesh->BuildFromMeshDescriptions({&D},P);auto* Body=Mesh->GetBodySetup();
    Body->CollisionTraceFlag=CTF_UseComplexAsSimple;Body->bDoubleSidedGeometry=true;Body->InvalidatePhysicsData();Body->CreatePhysicsMeshes();
    G.Mesh=Mesh;G.Json->SetArrayField(TEXT("vertices_cm"),Vertices);G.Json->SetArrayField(TEXT("triangles"),Triangles);
    G.Json->SetNumberField(TEXT("source_lod"),0);G.Json->SetNumberField(TEXT("source_material_index"),0);
    G.Json->SetStringField(TEXT("collision"),TEXT("Exact woody triangles, complex-as-simple, double-sided; no hull filling and no leaf cards"));Cache.Add(Source,G);return G;
}
UStaticMesh* CollisionMesh(UStaticMesh* Source){return Selected(Source->GetPathName())?Build(Source,GetTransientPackage()).Mesh.Get():Source;}
bool LocalProbes(const FString& MeshPath,TArray<FVector>& Points,TArray<FVector>& Normals){for(const auto& K:Cache)if(K.Key->GetPathName()==MeshPath){Points=K.Value.Points;Normals=K.Value.Normals;return true;}return false;}
J Query(const FHitResult& H,bool Found,UInstancedStaticMeshComponent* C,int Index){auto R=MakeShared<FJsonObject>();R->SetBoolField(TEXT("hit"),Found);R->SetBoolField(TEXT("target_hit"),Found&&H.GetComponent()==C&&H.Item==Index);if(Found){R->SetArrayField(TEXT("point_cm"),Vec(H.ImpactPoint));R->SetStringField(TEXT("component"),H.GetComponent()?H.GetComponent()->GetPathName():TEXT(""));R->SetNumberField(TEXT("instance_index"),H.Item);}return R;}
J Observe(const State& S,const Geometry* G=nullptr) {
    auto R=MakeShared<FJsonObject>();auto* C=S.Source.Get();auto* P=S.Proxy.Get();bool Same=C&&P&&C->IsRegistered()&&P->IsRegistered()&&C->GetStaticMesh()&&C->GetStaticMesh()->GetPathName()==S.Mesh&&C->GetInstanceCount()==S.Transforms.Num()&&P->GetInstanceCount()==S.Transforms.Num();
    R->SetStringField(TEXT("source_component"),S.Path);R->SetStringField(TEXT("source_mesh"),S.Mesh);R->SetStringField(TEXT("proxy_component"),P?P->GetPathName():TEXT(""));
    int Bodies=0;double Error=0.;A Queries;const bool SensorOnly=IsFallenBranch(S.Mesh);
    R->SetStringField(TEXT("collision_rule"),SensorOnly?TEXT("fallen_branch_sensor_only"):TEXT("woody_lod0_material0_exact_triangles"));
    if(Same)for(int i=0;i<S.Transforms.Num();++i){FTransform T,B;C->GetInstanceTransform(i,T,true);P->GetInstanceTransform(i,B,true);Same&=T.Equals(S.Transforms[i],1e-6);auto TM=T.ToMatrixWithScale(),BM=B.ToMatrixWithScale();for(int j=0;j<4;++j)for(int k=0;k<4;++k)Error=FMath::Max(Error,FMath::Abs(TM.M[j][k]-BM.M[j][k]));if(P->InstanceBodies.IsValidIndex(i)&&P->InstanceBodies[i]&&P->InstanceBodies[i]->IsValidBodyInstance()) {
        auto* Body=P->InstanceBodies[i];
        const bool Correct=SensorOnly?(Body->GetCollisionEnabled()==ECollisionEnabled::QueryOnly&&Body->GetResponseToChannel(ECC_Pawn)==ECR_Ignore&&Body->GetResponseToChannel(ECC_WorldDynamic)==ECR_Ignore&&Body->GetResponseToChannel(ECC_Visibility)==ECR_Block):(Body->GetCollisionEnabled()==ECollisionEnabled::QueryAndPhysics&&Body->GetResponseToChannel(ECC_Pawn)==ECR_Block);
        if(Correct)++Bodies;
    }}
    if(G&&C)for(int k=0;k<FMath::Min(16,S.Transforms.Num());++k){int Index=(S.Transforms.Num()-1)*k/FMath::Min(15,S.Transforms.Num()-1);FTransform T=S.Transforms[Index];auto Row=MakeShared<FJsonObject>();Row->SetNumberField(TEXT("instance_index"),Index);A Rays;
        for(int j=0;j<G->Points.Num();++j){FVector Pos=T.TransformPosition(G->Points[j]),Normal=T.TransformVectorNoScale(G->Normals[j]).GetSafeNormal();FVector Start=Pos+Normal*2.,End=Pos-Normal*2.;FHitResult H,D;bool Hit=World->LineTraceSingleByChannel(H,Start,End,ECC_Pawn,FCollisionQueryParams(SCENE_QUERY_STAT(RigidVegetationProbe),false));auto* Target=P?P:C;auto* B=Target->InstanceBodies.IsValidIndex(Index)?Target->InstanceBodies[Index]:nullptr;bool Direct=B&&B->LineTrace(D,Start,End,false);auto Q=MakeShared<FJsonObject>();Q->SetArrayField(TEXT("start_cm"),Vec(Start));Q->SetArrayField(TEXT("end_cm"),Vec(End));Q->SetObjectField(TEXT("body_query"),Query(D,Direct,Target,Index));Q->SetObjectField(TEXT("world_query"),Query(H,Hit,Target,Index));
            FHitResult Sensor,Wheel;bool SensorHit=World->LineTraceSingleByChannel(Sensor,Start,End,ECC_Visibility,FCollisionQueryParams(SCENE_QUERY_STAT(FallenBranchSensorProbe),true));
            bool WheelHit=World->LineTraceSingleByChannel(Wheel,Start,End,ECC_WorldDynamic,FCollisionQueryParams(SCENE_QUERY_STAT(FallenBranchWheelProbe),false));
            Q->SetObjectField(TEXT("sensor_query"),Query(Sensor,SensorHit,Target,Index));Q->SetObjectField(TEXT("wheel_query"),Query(Wheel,WheelHit,Target,Index));Rays.Add(MakeShared<FJsonValueObject>(Q));}
        Row->SetArrayField(TEXT("rays"),Rays);Queries.Add(MakeShared<FJsonValueObject>(Row));}
    R->SetNumberField(TEXT("instance_count"),S.Transforms.Num());R->SetNumberField(TEXT("valid_bodies"),Bodies);R->SetNumberField(TEXT("max_matrix_residual_cm"),Error);
    R->SetBoolField(TEXT("source_unchanged"),Same);R->SetBoolField(TEXT("hidden"),P&&!P->IsVisible()&&P->bHiddenInGame);R->SetBoolField(TEXT("healthy"),Same&&Error<.01&&Bodies==S.Transforms.Num()&&P&&!P->IsVisible()&&P->bHiddenInGame);R->SetArrayField(TEXT("probes"),Queries);return R;
}
J Checkpoint(UWorld* W) {
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("schema"),TEXT("rigid-vegetation-checkpoint-v1"));R->SetStringField(TEXT("run_id"),RunId);R->SetNumberField(TEXT("world_seconds"),W->GetTimeSeconds());R->SetBoolField(TEXT("active"),Ready&&World.Get()==W);
    bool OK=Ready&&World.Get()==W;A Rows,Unexpected,Streamed;TSet<FString> Present;
    if(OK) {for(const auto& S:States){auto O=Observe(S);OK&=O->GetBoolField(TEXT("healthy"));Rows.Add(MakeShared<FJsonValueObject>(O));Present.Add(S.Path);}
        for(TObjectIterator<UInstancedStaticMeshComponent> It;It;++It)if(It->GetWorld()==W&&It->IsRegistered()&&It->GetStaticMesh()&&Selected(It->GetStaticMesh()->GetPathName())){if(It->GetInstanceCount()==0){if(It->PerInstanceRenderData.IsValid()&&It->PerInstanceRenderData->InstanceBuffer_GameThread.IsValid()&&It->PerInstanceRenderData->InstanceBuffer_GameThread->GetNumInstances()>0)Streamed.Add(MakeShared<FJsonValueString>(It->GetPathName()));continue;}if(!Present.Remove(It->GetPathName())){OK=false;Unexpected.Add(MakeShared<FJsonValueString>(It->GetPathName()));}}
        OK&=Present.IsEmpty();}
    R->SetStringField(TEXT("fallen_branch_collision_policy"),TEXT("sensor_only"));
    R->SetArrayField(TEXT("components"),Rows);R->SetArrayField(TEXT("unexpected_sources"),Unexpected);R->SetArrayField(TEXT("required_streamed_sources"),Streamed);R->SetBoolField(TEXT("healthy"),OK&&Rows.Num()==3);return R;
}
void Run(const TArray<FString>& Args) {
    if(Args.Num()!=1)return;FString Text;J Request;if(!FFileHelper::LoadFileToString(Text,*Args[0])||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Request))return;
    FString Output=Request->GetStringField(TEXT("output"));if(FPaths::FileExists(Output))return;
    UWorld* W=nullptr;for(TObjectIterator<UWorld> It;It;++It)if(It->WorldType==EWorldType::Game||It->WorldType==EWorldType::PIE){W=*It;break;}
    if(!W||W->GetOutermost()->GetName()!=Request->GetStringField(TEXT("map")))return;
    auto R=MakeShared<FJsonObject>();const FString Op=Request->GetStringField(TEXT("operation"));
    if(Op==TEXT("repair")&&!Ready) {
        World=W;RunId=Request->GetStringField(TEXT("run_id"));States.Empty();TArray<UInstancedStaticMeshComponent*> Sources;
        for(TObjectIterator<UInstancedStaticMeshComponent> It;It;++It)if(It->GetWorld()==W&&It->IsRegistered()&&It->GetInstanceCount()>0&&It->GetStaticMesh()&&Selected(It->GetStaticMesh()->GetPathName()))Sources.Add(*It);
        A Rows,Geometries;
        for(auto* C:Sources) {
            auto G=Build(C->GetStaticMesh(),C->GetOwner());if(!G.Mesh)continue;Geometries.Add(MakeShared<FJsonValueObject>(G.Json));
            State S;S.Source=C;S.Path=C->GetPathName();S.Mesh=C->GetStaticMesh()->GetPathName();A Transforms;
            for(int i=0;i<C->GetInstanceCount();++i){FTransform T;C->GetInstanceTransform(i,T,true);S.Transforms.Add(T);Transforms.Add(MakeShared<FJsonValueArray>(Matrix(T)));}
            auto Row=MakeShared<FJsonObject>();Row->SetObjectField(TEXT("before"),Observe(S,&G));Row->SetArrayField(TEXT("world_matrices_3x4_cm"),Transforms);
            auto* P=NewObject<UInstancedStaticMeshComponent>(C->GetOwner(),NAME_None,RF_Transient);P->ComponentTags.Add(Tag);P->SetMobility(EComponentMobility::Static);P->SetStaticMesh(G.Mesh);P->SetWorldTransform(FTransform::Identity);
            P->SetVisibility(false);P->SetHiddenInGame(true);P->SetCastShadow(false);P->SetRenderInMainPass(false);P->SetCanEverAffectNavigation(false);P->SetGenerateOverlapEvents(false);
            P->SetCollisionObjectType(ECC_WorldStatic);P->SetCollisionResponseToAllChannels(ECR_Block);P->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
            ApplyFallenBranchPolicy(P,S.Mesh);ApplyFallenBranchPolicy(C,S.Mesh);
            C->GetOwner()->AddInstanceComponent(P);for(auto T:S.Transforms)P->AddInstance(T,true);P->RegisterComponentWithWorld(W);S.Proxy=P;
            Row->SetObjectField(TEXT("after"),Observe(S,&G));Rows.Add(MakeShared<FJsonValueObject>(Row));States.Add(S);
        }
        Ready=true;R->SetArrayField(TEXT("repairs"),Rows);R->SetArrayField(TEXT("geometries"),Geometries);
    }else if(Op==TEXT("observe")&&Ready&&RunId==Request->GetStringField(TEXT("run_id"))) {
        A Rows;for(const auto& S:States){auto G=Build(S.Source->GetStaticMesh(),S.Source->GetOwner());Rows.Add(MakeShared<FJsonValueObject>(Observe(S,&G)));}R->SetArrayField(TEXT("observations"),Rows);
    }else return;
    R->SetObjectField(TEXT("checkpoint"),Checkpoint(W));R->SetStringField(TEXT("schema"),TEXT("rigid-vegetation-reference-v1"));R->SetStringField(TEXT("run_id"),RunId);R->SetNumberField(TEXT("world_seconds"),W->GetTimeSeconds());R->SetStringField(TEXT("scope"),TEXT("Frozen placed woody sections only; any source topology/transform changes invalidate capture. Original render components unchanged; new collision affects native rigid queries."));
    FJsonSerializer::Serialize(R,TJsonWriterFactory<>::Create(&Text));FFileHelper::SaveStringToFile(Text,*Output);
}
FAutoConsoleCommand Command(TEXT("LabelAudit.RigidVegetation"),TEXT("Repair exact frozen woody sections; request JSON"),FConsoleCommandWithArgsDelegate::CreateStatic(&Run));
}
