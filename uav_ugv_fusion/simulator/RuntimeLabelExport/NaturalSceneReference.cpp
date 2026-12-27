// P2 source preservation and narrowly scoped rigid-rock repair. No render or
// material changes; no map/asset save. All mutations affect this game world only.
#include "CoreMinimal.h"
#include "HAL/IConsoleManager.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Engine/World.h"
#include "Engine/StaticMesh.h"
#include "Engine/InstancedStaticMesh.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "LandscapeHeightfieldCollisionComponent.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/BodyInstance.h"
#include "Interfaces/Interface_CollisionDataProvider.h"
#include "Chaos/HeightField.h"
#include "UObject/UObjectIterator.h"
#include "StreamedRockPhysics.h"

namespace NaturalReference {
using J = TSharedPtr<FJsonObject>;
TArray<TSharedPtr<FJsonValue>> Vec(const FVector& P) {
    return {MakeShared<FJsonValueNumber>(P.X),MakeShared<FJsonValueNumber>(P.Y),MakeShared<FJsonValueNumber>(P.Z)};
}
J Pose(const FTransform& T) {
    auto R=MakeShared<FJsonObject>();R->SetArrayField(TEXT("position_cm"),Vec(T.GetLocation()));
    R->SetArrayField(TEXT("scale"),Vec(T.GetScale3D()));const auto Q=T.GetRotation();
    R->SetArrayField(TEXT("quaternion_xyzw"),{MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)});return R;
}
template<class T> bool Binary(const FString& Path,const TArray<T>& Data) {
    return FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Data.GetData()),Data.Num()*sizeof(T)),*Path);
}
J Hit(const FHitResult& H,bool Found) {
    auto R=MakeShared<FJsonObject>();R->SetBoolField(TEXT("hit"),Found);
    if(Found) {R->SetArrayField(TEXT("point_cm"),Vec(H.ImpactPoint));R->SetArrayField(TEXT("normal"),Vec(H.ImpactNormal));
        R->SetStringField(TEXT("component"),H.GetComponent()?H.GetComponent()->GetPathName():TEXT(""));R->SetNumberField(TEXT("instance_index"),H.Item);}
    return R;
}
J Probe(UWorld* W,UStaticMeshComponent* C,int Index) {
    FTransform T=C->GetComponentTransform();
    if(auto* I=Cast<UInstancedStaticMeshComponent>(C))I->GetInstanceTransform(Index,T,true);
    const FBoxSphereBounds B=C->GetStaticMesh()->GetBounds();
    TArray<TSharedPtr<FJsonValue>> Rays;
    TArray<FVector> LocalPoints;
    for(const FVector Offset:{FVector::ZeroVector,FVector(.25,0,0),FVector(-.25,0,0),FVector(0,.25,0),FVector(0,-.25,0)})LocalPoints.Add(B.Origin+Offset*B.BoxExtent);
    // These assets contain disconnected stones. Their aggregate bound centre
    // can lie in empty space. Select every convex's interior centroid from the
    // unmodified asset BEFORE either query, retaining the empty-space controls.
    if(auto* Body=C->GetStaticMesh()->GetBodySetup())for(const auto& E:Body->AggGeom.ConvexElems)if(E.VertexData.Num()) {
        FVector P=FVector::ZeroVector;for(const auto& V:E.VertexData)P+=V;P/=E.VertexData.Num();LocalPoints.Add(E.GetTransform().TransformPosition(P));
    }
    for(int PointIndex=0;PointIndex<LocalPoints.Num();++PointIndex) {
        const FVector P=T.TransformPosition(LocalPoints[PointIndex]);
        const double Span=B.SphereRadius*T.GetScale3D().GetAbsMax()+100.;
        const FVector Start=P+FVector(0,0,Span),End=P-FVector(0,0,Span);
        FCollisionQueryParams Params(SCENE_QUERY_STAT(NaturalRockProbe),false);FHitResult H;
        bool Found=W->LineTraceSingleByChannel(H,Start,End,ECC_Pawn,Params);
        auto R=Hit(H,Found);R->SetArrayField(TEXT("start_cm"),Vec(Start));R->SetArrayField(TEXT("end_cm"),Vec(End));
        R->SetStringField(TEXT("probe_basis"),PointIndex<5?TEXT("aggregate_bound_control"):TEXT("native_convex_centroid"));
        R->SetBoolField(TEXT("target_hit"),Found && H.GetComponent()==C && (!Cast<UInstancedStaticMeshComponent>(C)||H.Item==Index));
        FHitResult S,V;
        const bool Sensor=W->LineTraceSingleByChannel(S,Start,End,ECC_Visibility,FCollisionQueryParams(SCENE_QUERY_STAT(SmallRockVisibleProbe),true));
        const bool Wheel=W->LineTraceSingleByChannel(V,Start,End,ECC_WorldDynamic,Params);
        auto SensorRow=Hit(S,Sensor),WheelRow=Hit(V,Wheel);
        SensorRow->SetBoolField(TEXT("target_hit"),Sensor&&S.GetComponent()==C&&(!Cast<UInstancedStaticMeshComponent>(C)||S.Item==Index));
        WheelRow->SetBoolField(TEXT("target_hit"),Wheel&&V.GetComponent()==C&&(!Cast<UInstancedStaticMeshComponent>(C)||V.Item==Index));
        R->SetObjectField(TEXT("sensor_query"),SensorRow);R->SetObjectField(TEXT("wheel_query"),WheelRow);
        Rays.Add(MakeShared<FJsonValueObject>(R));
    }
    auto R=MakeShared<FJsonObject>();R->SetNumberField(TEXT("instance_index"),Index);R->SetObjectField(TEXT("transform"),Pose(T));R->SetArrayField(TEXT("rays"),Rays);return R;
}
J Heightfield(ULandscapeHeightfieldCollisionComponent* C,const Chaos::FHeightField* HF,
              bool Simple,const FString& Folder,const FString& Stem,bool& Ok) {
    auto R=MakeShared<FJsonObject>();R->SetBoolField(TEXT("available"),HF!=nullptr);if(!HF)return R;
    const int Rows=HF->GetNumRows(),Cols=HF->GetNumCols();
    if(Rows<2||Cols<2){Ok=false;return R;}
    const FTransform Component=C->GetComponentTransform();FTransform NoScale=Component;NoScale.SetScale3D(FVector::OneVector);
    const double XY=Simple?C->CollisionScale*C->CollisionSizeQuads/C->SimpleCollisionSizeQuads:C->CollisionScale;
    const FVector Base=Simple?Component.GetScale3D().GetAbs():Component.GetScale3D();
    const FVector Scale=Base*FVector(XY,XY,1./128.);
    TArray<double> Heights;TArray<uint8> Holes,Materials;
    Heights.Reserve(Rows*Cols);Holes.Reserve((Rows-1)*(Cols-1));Materials.Reserve((Rows-1)*(Cols-1));
    for(int i=0;i<Rows*Cols;++i)Heights.Add(HF->GetHeight(i));
    for(int i=0;i<(Rows-1)*(Cols-1);++i){Holes.Add(HF->IsHole(i)?1:0);Materials.Add(HF->GetMaterialIndex(i));}
    const FString HeightsName=Stem+TEXT("_heights.f64"),HolesName=Stem+TEXT("_holes.u8"),MatsName=Stem+TEXT("_materials.u8");
    Ok=Binary(Folder/TEXT("geometry")/HeightsName,Heights)&&Binary(Folder/TEXT("geometry")/HolesName,Holes)&&Binary(Folder/TEXT("geometry")/MatsName,Materials)&&Ok;
    R->SetNumberField(TEXT("rows"),Rows);R->SetNumberField(TEXT("columns"),Cols);R->SetStringField(TEXT("height_file"),TEXT("geometry/")+HeightsName);
    R->SetStringField(TEXT("hole_file"),TEXT("geometry/")+HolesName);R->SetStringField(TEXT("material_file"),TEXT("geometry/")+MatsName);
    R->SetArrayField(TEXT("grid_scale_cm"),Vec(Scale));R->SetObjectField(TEXT("rigid_world_transform"),Pose(NoScale));
    R->SetStringField(TEXT("layout"),TEXT("row-major: height[row*columns+column]; world=rigid_transform([column,row,height]*grid_scale_cm); holes row-major cells"));
    TArray<TSharedPtr<FJsonValue>> Queries;
    for(int iy=1;iy<=3;++iy)for(int ix=1;ix<=3;++ix) {
        const int X=(Cols-1)*ix/4,Y=(Rows-1)*iy/4;
        const FVector Expected=NoScale.TransformPosition(FVector(X,Y,Heights[Y*Cols+X])*Scale);
        const FVector Axis=NoScale.TransformVector(FVector(0,0,10000));
        FCollisionQueryParams Params(SCENE_QUERY_STAT(NaturalHeightfieldProbe),!Simple);FHitResult H;
        bool Found=C->LineTraceComponent(H,Expected+Axis,Expected-Axis,Params);
        auto Q=Hit(H,Found);Q->SetNumberField(TEXT("column"),X);Q->SetNumberField(TEXT("row"),Y);
        Q->SetArrayField(TEXT("expected_vertex_world_cm"),Vec(Expected));Q->SetBoolField(TEXT("trace_complex"),!Simple);
        Queries.Add(MakeShared<FJsonValueObject>(Q));
    }
    R->SetArrayField(TEXT("native_probe_queries"),Queries);return R;
}
void Run(const TArray<FString>& Args) {
    if(Args.Num()!=1)return;
    FString Text;TSharedPtr<FJsonObject> Request;
    if(!FFileHelper::LoadFileToString(Text,*Args[0])||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Request)||!Request.IsValid())return;
    if(Request->GetStringField(TEXT("schema"))!=TEXT("natural-scene-reference-request-v1"))return;
    const FString Mode=Request->GetStringField(TEXT("mode")),Folder=Request->GetStringField(TEXT("output"));
    if((Mode!=TEXT("inspect")&&Mode!=TEXT("repair_rigid_rocks"))||Folder.IsEmpty()||Request->GetStringField(TEXT("run_id")).IsEmpty())return;
    if(IFileManager::Get().FileExists(*(Folder/TEXT("reference.json"))))return;
    UWorld* W=nullptr;for(TObjectIterator<UWorld> It;It;++It)if(It->WorldType==EWorldType::Game||It->WorldType==EWorldType::PIE){W=*It;break;}
    if(!W||W->GetOutermost()->GetName()!=Request->GetStringField(TEXT("expected_map")))return;
    IFileManager::Get().MakeDirectory(*(Folder/TEXT("geometry")),true);
    auto Out=MakeShared<FJsonObject>();Out->SetStringField(TEXT("schema"),TEXT("natural-scene-reference-v1"));
    Out->SetStringField(TEXT("run_id"),Request->GetStringField(TEXT("run_id")));Out->SetStringField(TEXT("world_package"),W->GetOutermost()->GetName());
    Out->SetNumberField(TEXT("world_time_before"),W->GetTimeSeconds());Out->SetStringField(TEXT("mode"),Mode);
    Out->SetStringField(TEXT("small_rock_collision_policy"),StreamedRockPhysics::SmallRockSensorOnly(W)?TEXT("sensor_only"):TEXT("rigid"));
    const TSet<FString> RockMeshes={TEXT("/Game/RuralAustralia/StaticMeshes/Rocks/Rock_S_01/SM_Rock_S_01.SM_Rock_S_01"),TEXT("/Game/RuralAustralia/StaticMeshes/Rocks/Rock_S_02/SM_Rock_S_02.SM_Rock_S_02")};
    TArray<TSharedPtr<FJsonValue>> Repairs,Meshes,Landscapes;TSet<UStaticMesh*> Seen;bool Ok=true;
    for(TObjectIterator<UStaticMeshComponent> It;It;++It) {
        UStaticMeshComponent* C=*It;if(C->GetWorld()!=W||!C->IsRegistered()||!C->GetStaticMesh()||C->ComponentHasTag(TEXT("DatasetRigidGrassProxy")))continue;
        UStaticMesh* Mesh=C->GetStaticMesh();UBodySetup* Body=Mesh->GetBodySetup();
        if(RockMeshes.Contains(Mesh->GetPathName())) {
            auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("component"),C->GetPathName());R->SetStringField(TEXT("mesh"),Mesh->GetPathName());
            auto* I=Cast<UInstancedStaticMeshComponent>(C);const int Count=I?I->GetInstanceCount():1;
            R->SetNumberField(TEXT("instance_count"),Count);R->SetNumberField(TEXT("before_collision_enabled"),int(C->GetCollisionEnabled()));
            R->SetNumberField(TEXT("before_pawn_response"),int(C->GetCollisionResponseToChannel(ECC_Pawn)));
            TArray<TSharedPtr<FJsonValue>> Before,After;TSet<int> Indices;
            for(int k=0;k<16 && k<Count;++k)Indices.Add(Count==1?0:(Count-1)*k/FMath::Min(15,Count-1));
            for(int Index:Indices)Before.Add(MakeShared<FJsonValueObject>(Probe(W,C,Index)));
            const bool HasShape=Body&&Body->AggGeom.GetElementCount()>0;
            if(Mode==TEXT("repair_rigid_rocks")&&HasShape&&Count>0) {
                C->SetCollisionResponseToChannel(ECC_Pawn,ECR_Block);C->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
                // ISM bodies copy the component's BodyInstance when created.
                // Updating only the template does not refresh existing per-
                // instance filters. Recreate from the new template explicitly.
                C->RecreatePhysicsState();
            }
            StreamedRockPhysics::ApplySmallRockPolicy(C);
            if(!HasShape)Ok=false;
            int ValidBodies=0;if(I)for(auto* B:I->InstanceBodies)if(B&&B->IsValidBodyInstance())++ValidBodies;
            R->SetNumberField(TEXT("created_instance_bodies"),I?I->InstanceBodies.Num():0);R->SetNumberField(TEXT("valid_instance_bodies"),ValidBodies);
            int EnabledBodies=0;if(I)for(auto* B:I->InstanceBodies)if(B&&B->GetCollisionEnabled()==ECollisionEnabled::QueryAndPhysics&&B->GetResponseToChannel(ECC_Pawn)==ECR_Block)++EnabledBodies;
            R->SetNumberField(TEXT("blocking_instance_bodies"),EnabledBodies);
            int SensorBodies=0;if(I)for(auto* B:I->InstanceBodies)if(B&&B->IsValidBodyInstance()&&B->GetCollisionEnabled()==ECollisionEnabled::QueryOnly&&B->GetResponseToChannel(ECC_Pawn)==ECR_Ignore&&B->GetResponseToChannel(ECC_WorldDynamic)==ECR_Ignore&&B->GetResponseToChannel(ECC_Visibility)==ECR_Block)++SensorBodies;
            R->SetNumberField(TEXT("sensor_only_instance_bodies"),SensorBodies);
            R->SetNumberField(TEXT("after_wheel_response"),int(C->GetCollisionResponseToChannel(ECC_WorldDynamic)));
            R->SetNumberField(TEXT("after_visibility_response"),int(C->GetCollisionResponseToChannel(ECC_Visibility)));
            if(I&&Count==0&&I->PerInstanceRenderData.IsValid()) {
                auto Data=I->PerInstanceRenderData->InstanceBuffer_GameThread;TArray<double> Transforms;
                if(Data.IsValid())for(int i=0;i<Data->GetNumInstances();++i)if(Data->IsValidIndex(i)) {
                    FRenderTransform Local;Data->GetInstanceTransform(i,Local);FMatrix M=FMatrix(Local.ToMatrix44f());
                    if(auto* H=Cast<UHierarchicalInstancedStaticMeshComponent>(I))M.SetOrigin(M.GetOrigin()+H->TranslatedInstanceSpaceOrigin);
                    M=M*I->GetComponentTransform().ToMatrixWithScale();
                    for(int row=0;row<3;++row){for(int col=0;col<3;++col)Transforms.Add(M.M[col][row]);Transforms.Add(M.M[3][row]);}
                }
                FString Name=FString::Printf(TEXT("render_only_rocks_%04d_transform.f64"),Repairs.Num());
                Ok=Binary(Folder/TEXT("geometry")/Name,Transforms)&&Ok;
                R->SetNumberField(TEXT("render_only_instances"),Transforms.Num()/12);R->SetStringField(TEXT("render_only_transform_file"),TEXT("geometry/")+Name);
                R->SetStringField(TEXT("render_only_scope"),TEXT("preserved render-buffer transforms; physics repair for streamed render-only instances remains unresolved"));
            }
            for(int Index:Indices)After.Add(MakeShared<FJsonValueObject>(Probe(W,C,Index)));
            R->SetBoolField(TEXT("native_simple_shape_available"),HasShape);R->SetNumberField(TEXT("after_collision_enabled"),int(C->GetCollisionEnabled()));
            R->SetNumberField(TEXT("after_pawn_response"),int(C->GetCollisionResponseToChannel(ECC_Pawn)));R->SetArrayField(TEXT("before_probes"),Before);R->SetArrayField(TEXT("after_probes"),After);
            Repairs.Add(MakeShared<FJsonValueObject>(R));
        }
        if(Seen.Contains(Mesh))continue;Seen.Add(Mesh);
        auto M=MakeShared<FJsonObject>();M->SetStringField(TEXT("mesh"),Mesh->GetPathName());
        M->SetNumberField(TEXT("collision_trace_flag"),Body?int(Body->CollisionTraceFlag):-1);
        M->SetNumberField(TEXT("native_simple_shape_count"),Body?Body->AggGeom.GetElementCount():0);
        FTriMeshCollisionData Tri;bool Available=Mesh->GetPhysicsTriMeshData(&Tri,false);
        M->SetBoolField(TEXT("complex_geometry_available"),Available);
        if(Available) {
            TArray<float> Vertices;TArray<int32> Faces,Materials;
            for(const auto& V:Tri.Vertices){Vertices.Add(V.X);Vertices.Add(V.Y);Vertices.Add(V.Z);}
            for(const auto& F:Tri.Indices){Faces.Add(F.v0);Faces.Add(F.v1);Faces.Add(F.v2);}
            for(auto V:Tri.MaterialIndices)Materials.Add(V);
            FString Stem=FString::Printf(TEXT("mesh_%04d"),Meshes.Num());
            Ok=Binary(Folder/TEXT("geometry")/(Stem+TEXT("_xyz.f32")),Vertices)&&Binary(Folder/TEXT("geometry")/(Stem+TEXT("_triangles.i32")),Faces)&&Binary(Folder/TEXT("geometry")/(Stem+TEXT("_materials.i32")),Materials)&&Ok;
            M->SetStringField(TEXT("vertices_file"),TEXT("geometry/")+Stem+TEXT("_xyz.f32"));M->SetStringField(TEXT("triangles_file"),TEXT("geometry/")+Stem+TEXT("_triangles.i32"));M->SetStringField(TEXT("materials_file"),TEXT("geometry/")+Stem+TEXT("_materials.i32"));
            M->SetNumberField(TEXT("vertices"),Tri.Vertices.Num());M->SetNumberField(TEXT("triangles"),Tri.Indices.Num());M->SetBoolField(TEXT("flip_normals"),Tri.bFlipNormals);
        }
        Meshes.Add(MakeShared<FJsonValueObject>(M));
    }
    for(TObjectIterator<ULandscapeHeightfieldCollisionComponent> It;It;++It) {
        auto* C=*It;if(C->GetWorld()!=W||!C->IsRegistered())continue;
        auto L=MakeShared<FJsonObject>();L->SetStringField(TEXT("component"),C->GetPathName());L->SetObjectField(TEXT("component_transform"),Pose(C->GetComponentTransform()));
        L->SetNumberField(TEXT("collision_enabled"),int(C->GetCollisionEnabled()));L->SetNumberField(TEXT("pawn_response"),int(C->GetCollisionResponseToChannel(ECC_Pawn)));
        FString Stem=FString::Printf(TEXT("landscape_%04d"),Landscapes.Num());auto* Ref=C->HeightfieldRef.GetReference();
        L->SetObjectField(TEXT("complex"),Heightfield(C,Ref?Ref->Heightfield.Get():nullptr,false,Folder,Stem+TEXT("_complex"),Ok));
        L->SetObjectField(TEXT("simple"),Heightfield(C,Ref?Ref->HeightfieldSimple.Get():nullptr,true,Folder,Stem+TEXT("_simple"),Ok));
        if(!Ref||!Ref->Heightfield)Ok=false;Landscapes.Add(MakeShared<FJsonValueObject>(L));
    }
    Out->SetArrayField(TEXT("rigid_rock_components"),Repairs);Out->SetArrayField(TEXT("meshes"),Meshes);Out->SetArrayField(TEXT("landscapes"),Landscapes);
    Out->SetBoolField(TEXT("complete"),Ok&&Landscapes.Num()>0&&Repairs.Num()>0);Out->SetNumberField(TEXT("world_time_after"),W->GetTimeSeconds());
    Out->SetStringField(TEXT("geometry_contract"),TEXT("Native simple shapes/instances remain in runtime_instances.json; complex mesh buffers plus actual Chaos landscape heights/holes here; little-endian binary; cm"));
    Out->SetStringField(TEXT("limits"),TEXT("Static source export, not safe labels; spline deformation, skeletal shapes, wind and other dynamic state require separate handling"));
    FJsonSerializer::Serialize(Out,TJsonWriterFactory<>::Create(&Text));
    const FString Temp=Folder/TEXT("reference.json.part");
    if(FFileHelper::SaveStringToFile(Text,*Temp))IFileManager::Get().Move(*(Folder/TEXT("reference.json")),*Temp);
}
FAutoConsoleCommand Command(TEXT("LabelAudit.NaturalSceneReference"),TEXT("Native landscape/mesh source export and exact rigid-rock runtime repair; request JSON"),FConsoleCommandWithArgsDelegate::CreateStatic(&Run));
}
