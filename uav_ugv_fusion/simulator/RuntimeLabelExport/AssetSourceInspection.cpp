// Read-only native LOD sections and static physics sources from frozen assets.
#include "CoreMinimal.h"
#include "HAL/IConsoleManager.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Engine/StaticMesh.h"
#include "Engine/SkeletalMesh.h"
#include "StaticMeshResources.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/PhysicsAsset.h"

namespace AssetInspection {
using J=TSharedPtr<FJsonObject>;using A=TArray<TSharedPtr<FJsonValue>>;
A Vec(const FVector& V){return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};}
J Pose(const FTransform& T){auto R=MakeShared<FJsonObject>();R->SetArrayField(TEXT("position_cm"),Vec(T.GetLocation()));R->SetArrayField(TEXT("scale"),Vec(T.GetScale3D()));auto Q=T.GetRotation();R->SetArrayField(TEXT("quaternion_xyzw"),{MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)});return R;}
J Shapes(const UBodySetup* B) {
    auto R=MakeShared<FJsonObject>();A Boxes,Spheres,Capsules,Convex;
    if(B) {
        for(const auto& E:B->AggGeom.BoxElems){auto S=MakeShared<FJsonObject>();S->SetObjectField(TEXT("local_transform"),Pose(E.GetTransform()));S->SetArrayField(TEXT("size_cm"),Vec(FVector(E.X,E.Y,E.Z)));Boxes.Add(MakeShared<FJsonValueObject>(S));}
        for(const auto& E:B->AggGeom.SphereElems){auto S=MakeShared<FJsonObject>();S->SetObjectField(TEXT("local_transform"),Pose(E.GetTransform()));S->SetNumberField(TEXT("radius_cm"),E.Radius);Spheres.Add(MakeShared<FJsonValueObject>(S));}
        for(const auto& E:B->AggGeom.SphylElems){auto S=MakeShared<FJsonObject>();S->SetObjectField(TEXT("local_transform"),Pose(E.GetTransform()));S->SetNumberField(TEXT("radius_cm"),E.Radius);S->SetNumberField(TEXT("length_cm"),E.Length);Capsules.Add(MakeShared<FJsonValueObject>(S));}
        for(const auto& E:B->AggGeom.ConvexElems){auto S=MakeShared<FJsonObject>();S->SetObjectField(TEXT("local_transform"),Pose(E.GetTransform()));A V;for(const auto& P:E.VertexData)V.Add(MakeShared<FJsonValueArray>(Vec(P)));S->SetArrayField(TEXT("vertices_cm"),V);Convex.Add(MakeShared<FJsonValueObject>(S));}
        R->SetNumberField(TEXT("native_element_count"),B->AggGeom.GetElementCount());R->SetNumberField(TEXT("collision_trace_flag"),int(B->CollisionTraceFlag));
    }
    R->SetArrayField(TEXT("boxes"),Boxes);R->SetArrayField(TEXT("spheres"),Spheres);R->SetArrayField(TEXT("capsules"),Capsules);R->SetArrayField(TEXT("convex"),Convex);return R;
}
void Run(const TArray<FString>& Args) {
    if(Args.Num()!=1)return;FString Text;J Request;
    if(!FFileHelper::LoadFileToString(Text,*Args[0])||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Request))return;
    const FString Output=Request->GetStringField(TEXT("output"));if(FPaths::FileExists(Output))return;
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("schema"),TEXT("frozen-native-asset-sources-v1"));A Meshes;bool OK=true;
    for(auto Name:Request->GetArrayField(TEXT("meshes"))) {
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Name->AsString());if(!Mesh){OK=false;continue;}
        auto M=MakeShared<FJsonObject>();M->SetStringField(TEXT("mesh"),Mesh->GetPathName());
        M->SetObjectField(TEXT("simple_collision"),Shapes(Mesh->GetBodySetup()));
        const auto& L=Mesh->GetLODForExport(0);A Vertices,UV,Sections;
        for(uint32 i=0;i<L.VertexBuffers.PositionVertexBuffer.GetNumVertices();++i){Vertices.Add(MakeShared<FJsonValueArray>(Vec(FVector(L.VertexBuffers.PositionVertexBuffer.VertexPosition(i)))));const auto T=L.VertexBuffers.StaticMeshVertexBuffer.GetVertexUV(i,0);UV.Add(MakeShared<FJsonValueArray>(A{MakeShared<FJsonValueNumber>(T.X),MakeShared<FJsonValueNumber>(T.Y)}));}
        auto Indices=L.IndexBuffer.GetArrayView();
        for(const auto& Section:L.Sections){auto S=MakeShared<FJsonObject>();S->SetNumberField(TEXT("material_index"),Section.MaterialIndex);S->SetBoolField(TEXT("native_collision_enabled"),Section.bEnableCollision);A Faces;for(uint32 i=0;i<Section.NumTriangles;++i){A F;for(int k=0;k<3;++k)F.Add(MakeShared<FJsonValueNumber>(Indices[Section.FirstIndex+3*i+k]));Faces.Add(MakeShared<FJsonValueArray>(F));}S->SetArrayField(TEXT("triangles"),Faces);Sections.Add(MakeShared<FJsonValueObject>(S));}
        M->SetArrayField(TEXT("vertices_cm"),Vertices);M->SetArrayField(TEXT("uv0"),UV);M->SetArrayField(TEXT("sections"),Sections);Meshes.Add(MakeShared<FJsonValueObject>(M));
    }
    R->SetArrayField(TEXT("meshes"),Meshes);
    auto* Mesh=LoadObject<USkeletalMesh>(nullptr,TEXT("/AirSim/VehicleAdv/CPHusky/CPHusky.CPHusky"));
    if(Mesh&&Mesh->GetPhysicsAsset()) {
        auto H=MakeShared<FJsonObject>();auto* Physics=Mesh->GetPhysicsAsset();H->SetStringField(TEXT("mesh"),Mesh->GetPathName());H->SetStringField(TEXT("physics_asset"),Physics->GetPathName());A Bones,Bodies;
        const auto& Ref=Mesh->GetRefSkeleton();
        for(int i=0;i<Ref.GetNum();++i){auto B=MakeShared<FJsonObject>();B->SetNumberField(TEXT("index"),i);B->SetStringField(TEXT("name"),Ref.GetBoneName(i).ToString());B->SetNumberField(TEXT("parent"),Ref.GetParentIndex(i));B->SetObjectField(TEXT("reference_local_pose"),Pose(Ref.GetRefBonePose()[i]));Bones.Add(MakeShared<FJsonValueObject>(B));}
        for(int i=0;i<Physics->SkeletalBodySetups.Num();++i){auto* B=Physics->SkeletalBodySetups[i].Get();auto S=Shapes(B);S->SetNumberField(TEXT("physics_asset_body_index"),i);S->SetStringField(TEXT("bone"),B->BoneName.ToString());S->SetNumberField(TEXT("physics_type"),int(B->PhysicsType));Bodies.Add(MakeShared<FJsonValueObject>(S));}
        H->SetArrayField(TEXT("bones"),Bones);H->SetArrayField(TEXT("bodies"),Bodies);R->SetObjectField(TEXT("husky"),H);
    }else OK=false;
    R->SetBoolField(TEXT("complete"),OK);R->SetStringField(TEXT("units"),TEXT("Native UE XYZ centimetres, UV0 unmodified; LOD0 before material WPO/opacity. Geometry and static collision only; no material stiffness measurement."));
    FJsonSerializer::Serialize(R,TJsonWriterFactory<>::Create(&Text));FFileHelper::SaveStringToFile(Text,*Output);
}
FAutoConsoleCommand Command(TEXT("LabelAudit.InspectAssets"),TEXT("Read native LOD0 sections and physics assets; no saves"),FConsoleCommandWithArgsDelegate::CreateStatic(&Run));
}
