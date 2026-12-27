// Transient, bounded fixtures and raw physics queries. Never save source assets.
#include "ControlledScene.h"
#include "Containers/Ticker.h"
#include "Engine/World.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/SkeletalMesh.h"
#include "EngineUtils.h"
#include "Components/StaticMeshComponent.h"
#include "Components/BoxComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/AggregateGeom.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Materials/MaterialInstanceConstant.h"
#include "ChaosWheeledVehicleMovementComponent.h"
#include "ChaosVehicleWheel.h"
#include "VehicleStateCapture.h"

namespace {
TArray<TSharedPtr<FJsonValue>> Vec(const FVector& V) {
    return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};
}
FVector ReadVec(const TSharedPtr<FJsonObject>& J,const TCHAR* Name) {
    const auto& A=J->GetArrayField(Name); return FVector(A[0]->AsNumber(),A[1]->AsNumber(),A[2]->AsNumber());
}
TSharedRef<FJsonObject> Pose(const FTransform& T) {
    auto J=MakeShared<FJsonObject>();J->SetArrayField(TEXT("position_cm"),Vec(T.GetLocation()));
    auto Q=T.GetRotation();J->SetArrayField(TEXT("quaternion_xyzw"),{MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)});
    J->SetArrayField(TEXT("scale"),Vec(T.GetScale3D()));return J;
}
TSharedRef<FJsonObject> HitJson(const FHitResult& H,bool Hit) {
    auto J=MakeShared<FJsonObject>();J->SetBoolField(TEXT("hit"),Hit);
    J->SetBoolField(TEXT("start_penetrating"),H.bStartPenetrating);
    J->SetNumberField(TEXT("time"),H.Time);J->SetNumberField(TEXT("distance_cm"),H.Distance);
    J->SetArrayField(TEXT("point_cm"),Vec(H.ImpactPoint));J->SetArrayField(TEXT("normal"),Vec(H.ImpactNormal));
    J->SetStringField(TEXT("actor"),H.GetActor()?H.GetActor()->GetName():TEXT(""));
    J->SetStringField(TEXT("component"),H.GetComponent()?H.GetComponent()->GetPathName():TEXT(""));return J;
}
void Run(const TArray<FString>& Args) {
    if(Args.Num()!=2 || FPaths::FileExists(Args[1]))return;
    FString Text;TSharedPtr<FJsonObject> Request;
    if(!FFileHelper::LoadFileToString(Text,*Args[0]) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Request))return;
    UWorld* W=nullptr;for(TObjectIterator<UWorld> It;It;++It)if(It->WorldType==EWorldType::Game||It->WorldType==EWorldType::PIE){W=*It;break;}
    if(!W)return;
    auto Out=MakeShared<FJsonObject>();Out->SetStringField(TEXT("schema"),TEXT("fusion-controlled-scene-result-v1"));
    Out->SetStringField(TEXT("run_id"),Request->GetStringField(TEXT("run_id")));
    Out->SetStringField(TEXT("world_package"),W->GetOutermost()->GetName());
    Out->SetNumberField(TEXT("world_time_seconds"),W->GetTimeSeconds());
    const FString Op=Request->GetStringField(TEXT("operation"));
    if(Op==TEXT("spawn")) {
        // Only our own transient actors may be removed, never map actors.
        TArray<AActor*> Old;for(TActorIterator<AActor> It(W);It;++It)if(It->Tags.Contains(TEXT("FusionControlledFixture")))Old.Add(*It);
        for(auto* A:Old)A->Destroy();
        auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
        for(auto V:Request->GetArrayField(TEXT("boxes"))) {
            auto J=V->AsObject();FActorSpawnParameters P;P.Name=MakeUniqueObjectName(W->PersistentLevel,AStaticMeshActor::StaticClass(),FName(*(TEXT("FusionFixture_")+J->GetStringField(TEXT("id")))));
            auto* A=W->SpawnActor<AStaticMeshActor>(FVector::ZeroVector,FRotator::ZeroRotator,P);
            if(!A){Out->SetStringField(TEXT("error"),TEXT("Fixture spawn failed"));continue;}
            A->Tags.Add(TEXT("FusionControlledFixture"));
            A->Tags.Add(FName(*J->GetStringField(TEXT("id"))));
            auto* C=A->GetStaticMeshComponent();C->SetMobility(EComponentMobility::Movable);C->SetStaticMesh(Cube);
            // A distinct constant instance makes the raster source ID identify this fixture.
            auto* M=NewObject<UMaterialInstanceConstant>(A);M->SetParentEditorOnly(Cube->GetMaterial(0));M->PostEditChange();C->SetMaterial(0,M);
            C->SetCollisionProfileName(TEXT("BlockAll"));C->SetGenerateOverlapEvents(true);
            const auto R=ReadVec(J,TEXT("pitch_yaw_roll_deg"));
            A->SetActorTransform(FTransform(FRotator(R.X,R.Y,R.Z),ReadVec(J,TEXT("center_cm")),ReadVec(J,TEXT("size_cm"))/100.));
        }
    } else if(Op==TEXT("repair_vehicle")) {
        for(TActorIterator<AActor> It(W);It;++It)if(It->GetName()==TEXT("Husky1")) {
            TArray<UBoxComponent*> Existing;It->GetComponents<UBoxComponent>(Existing);
            bool Present=false;for(auto* C:Existing)Present|=C->GetName()==TEXT("FusionTopPanelCollision");
            if(Present)continue;
            auto* Chassis=It->FindComponentByClass<USkeletalMeshComponent>();
            TArray<UStaticMeshComponent*> Parts;It->GetComponents<UStaticMeshComponent>(Parts);
            for(auto* Part:Parts)if(Part->GetStaticMesh()&&Part->GetStaticMesh()->GetName()==TEXT("CPHusky_TopPanel")&&Chassis) {
                FVector Min,Max;Part->GetLocalBounds(Min,Max);
                auto* Box=NewObject<UBoxComponent>(*It,TEXT("FusionTopPanelCollision"));
                It->AddInstanceComponent(Box);Box->SetBoxExtent((Max-Min)*.5);
                Box->SetCollisionProfileName(TEXT("BlockAll"));Box->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
                Box->SetSimulatePhysics(false);Box->RegisterComponent();
                FTransform T=Part->GetComponentTransform();T.SetLocation(T.TransformPosition((Max+Min)*.5));
                Box->SetWorldTransform(T);Box->WeldTo(Chassis,TEXT("CPHusky_Base"));
                // The conservative physical box is measured from this asset's
                // visible local bounds. It is a new explicitly versioned hull,
                // not a change to the source mesh or an assertion about stock physics.
            }
        }
    } else if(Op==TEXT("husky_dynamics")) {
        // Explicit opt-in simulation profile, applied at rest before driving.
        // Geometry, tire friction, mass and suspension are not modified.
        for(TActorIterator<AActor> It(W);It;++It)if(It->GetName()==TEXT("Husky1")) {
            auto* M=It->FindComponentByClass<UChaosWheeledVehicleMovementComponent>();
            if(!M || FMath::Abs(M->GetForwardSpeed())>3.0f) {
                Out->SetStringField(TEXT("error"),TEXT("Dynamics profile requires a stationary Husky"));break;
            }
            const float Effect=Request->GetNumberField(TEXT("engine_brake_effect"));
            const float Brake=Request->GetNumberField(TEXT("wheel_brake_torque_nm"));
            double RequestedRPM=M->EngineSetup.MaxRPM;
            Request->TryGetNumberField(TEXT("max_engine_rpm"),RequestedRPM);
            double YawMultiplier=1.0;
            Request->TryGetNumberField(TEXT("yaw_torque_multiplier"),YawMultiplier);
            const auto* Defaults=M->GetClass()->GetDefaultObject<UChaosWheeledVehicleMovementComponent>();
            // Component archetype carries the CPHusky Blueprint defaults.
            const auto* Archetype=Cast<UChaosWheeledVehicleMovementComponent>(M->GetArchetype());
            const float BaseYaw=(Archetype ? Archetype : Defaults)->TorqueControl.YawTorqueScaling;
            if(!FMath::IsFinite(Effect)||Effect<0||Effect>1||!FMath::IsFinite(Brake)||Brake<1||Brake>1500) {
                Out->SetStringField(TEXT("error"),TEXT("Dynamics profile out of bounds"));break;
            }
            if(!FMath::IsFinite(RequestedRPM)||RequestedRPM<=M->EngineSetup.EngineIdleRPM) {
                Out->SetStringField(TEXT("error"),TEXT("Maximum engine RPM must be finite and exceed idle RPM"));break;
            }
            if(!FMath::IsFinite(YawMultiplier)||YawMultiplier<1.0||YawMultiplier>3.0||
               !FMath::IsFinite(BaseYaw)||BaseYaw<=0.0f) {
                Out->SetStringField(TEXT("error"),TEXT("Yaw multiplier must be within [1,3] with positive blueprint yaw torque"));break;
            }
            auto D=MakeShared<FJsonObject>();
            D->SetNumberField(TEXT("previous_engine_brake_effect"),M->EngineSetup.EngineBrakeEffect);
            D->SetNumberField(TEXT("previous_max_engine_rpm"),M->EngineSetup.MaxRPM);
            D->SetNumberField(TEXT("engine_brake_effect"),Effect);
            D->SetNumberField(TEXT("wheel_brake_torque_nm"),Brake);
            D->SetNumberField(TEXT("max_engine_rpm"),RequestedRPM);
            D->SetNumberField(TEXT("previous_yaw_torque_scaling"),M->TorqueControl.YawTorqueScaling);
            D->SetNumberField(TEXT("base_yaw_torque_scaling"),BaseYaw);
            D->SetNumberField(TEXT("yaw_torque_multiplier"),YawMultiplier);
            D->SetNumberField(TEXT("yaw_torque_scaling"),BaseYaw*YawMultiplier);
            D->SetNumberField(TEXT("rotation_damping"),M->TorqueControl.RotationDamping);
            D->SetNumberField(TEXT("engine_idle_rpm"),M->EngineSetup.EngineIdleRPM);
            D->SetNumberField(TEXT("max_engine_torque_nm"),M->EngineSetup.MaxTorque);
            D->SetNumberField(TEXT("final_drive_ratio"),M->TransmissionSetup.FinalRatio);
            TArray<TSharedPtr<FJsonValue>> ForwardRatios,ReverseRatios;
            for(float Ratio:M->TransmissionSetup.ForwardGearRatios)ForwardRatios.Add(MakeShared<FJsonValueNumber>(Ratio));
            for(float Ratio:M->TransmissionSetup.ReverseGearRatios)ReverseRatios.Add(MakeShared<FJsonValueNumber>(Ratio));
            D->SetArrayField(TEXT("forward_gear_ratios"),ForwardRatios);
            D->SetArrayField(TEXT("reverse_gear_ratios"),ReverseRatios);
            M->EngineSetup.EngineBrakeEffect=Effect;
            // The CPHusky Blueprint overrides its C++ constructor with 500 RPM
            // and one forward gear. Apply the explicit runtime limit to Chaos,
            // keeping the torque curve, gearing, tires and body unchanged.
            M->EngineSetup.MaxRPM=RequestedRPM;
            M->TorqueControl.YawTorqueScaling=BaseYaw*YawMultiplier;
            M->RecreatePhysicsState();
            // The recreated transmission starts neutral. Clear the exposed
            // pre-recreation gear target so the next manual command re-engages.
            M->SetTargetGear(0,true);
            for(int i=0;i<M->GetNumWheels();++i)M->SetWheelMaxBrakeTorque(i,Brake);
            D->SetNumberField(TEXT("reported_max_engine_rpm"),M->GetEngineMaxRotationSpeed());
            Out->SetObjectField(TEXT("dynamics_profile"),D);
        }
    } else if(Op==TEXT("husky_telemetry")) {
        // Wheel/drive evidence without the unrelated full-scene source export.
        for(TActorIterator<AActor> It(W);It;++It)if(It->GetName()==TEXT("Husky1")) {
            auto* M=It->FindComponentByClass<UChaosWheeledVehicleMovementComponent>();
            if(!M || !M->PhysicsVehicleOutput())continue;
            auto V=MakeShared<FJsonObject>();V->SetObjectField(TEXT("actor_world"),Pose(It->GetActorTransform()));
            V->SetNumberField(TEXT("speed_m_s"),M->GetForwardSpeed()/100.f);
            V->SetNumberField(TEXT("rpm"),M->GetEngineRotationSpeed());
            V->SetNumberField(TEXT("maxrpm"),M->GetEngineMaxRotationSpeed());
            V->SetNumberField(TEXT("gear"),M->GetCurrentGear());
            TArray<TSharedPtr<FJsonValue>> Wheels;
            for(int i=0;i<M->Wheels.Num();++i) {
                auto* Wheel=M->Wheels[i].Get();
                if(!Wheel||i>=M->GetNumWheels()||!M->PhysicsVehicleOutput()->Wheels.IsValidIndex(i))continue;
                const auto& S=M->GetWheelState(i);auto J=MakeShared<FJsonObject>();
                J->SetNumberField(TEXT("index"),i);J->SetBoolField(TEXT("valid"),S.bIsValid);
                J->SetNumberField(TEXT("radius_cm"),Wheel->GetWheelRadius());
                J->SetNumberField(TEXT("angular_velocity_rad_s"),Wheel->GetWheelAngularVelocity());
                J->SetBoolField(TEXT("in_contact"),S.bInContact);J->SetBoolField(TEXT("slipping"),S.bIsSlipping);
                J->SetNumberField(TEXT("slip_magnitude"),S.SlipMagnitude);
                J->SetNumberField(TEXT("drive_torque"),S.DriveTorque);J->SetNumberField(TEXT("brake_torque"),S.BrakeTorque);
                Wheels.Add(MakeShared<FJsonValueObject>(J));
            }
            V->SetArrayField(TEXT("wheels"),Wheels);Out->SetObjectField(TEXT("husky_telemetry"),V);
        }
    } else if(Op==TEXT("vehicle_state")) {
        Out->SetObjectField(TEXT("vehicle_sources"),CaptureVehicleSources(W));
    } else if(Op==TEXT("teleport")) {
        for(auto V:Request->GetArrayField(TEXT("vehicles"))) {
            auto J=V->AsObject();for(TActorIterator<AActor> It(W);It;++It)if(It->GetName()==J->GetStringField(TEXT("name"))) {
                const auto R=ReadVec(J,TEXT("pitch_yaw_roll_deg"));
                It->SetActorLocationAndRotation(ReadVec(J,TEXT("center_cm")),FRotator(R.X,R.Y,R.Z),false,nullptr,ETeleportType::TeleportPhysics);
                TArray<UPrimitiveComponent*> Parts;It->GetComponents<UPrimitiveComponent>(Parts);
                for(auto* C:Parts)if(C->IsSimulatingPhysics()){C->SetPhysicsLinearVelocity(FVector::ZeroVector);C->SetPhysicsAngularVelocityInDegrees(FVector::ZeroVector);}
            }
        }
    } else if(Op==TEXT("query")) {
        FCollisionQueryParams Params(SCENE_QUERY_STAT(FusionControlledQuery),false);
        for(TActorIterator<AActor> It(W);It;++It)if(It->GetName()==TEXT("Husky1")||It->GetName()==TEXT("Drone1"))Params.AddIgnoredActor(*It);
        TArray<TSharedPtr<FJsonValue>> Rows;
        for(auto V:Request->GetArrayField(TEXT("queries"))) {
            auto J=V->AsObject();auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("id"),J->GetStringField(TEXT("id")));
            FHitResult H;bool Hit=false;auto Start=ReadVec(J,TEXT("start_cm")),End=ReadVec(J,TEXT("end_cm"));
            if(J->GetStringField(TEXT("kind"))==TEXT("ray"))Hit=W->LineTraceSingleByChannel(H,Start,End,ECC_Visibility,Params);
            else {
                auto R=ReadVec(J,TEXT("pitch_yaw_roll_deg"));
                Hit=W->SweepSingleByChannel(H,Start,End,FRotator(R.X,R.Y,R.Z).Quaternion(),ECC_Pawn,FCollisionShape::MakeBox(ReadVec(J,TEXT("half_extents_cm"))),Params);
            }
            Row->SetObjectField(TEXT("result"),HitJson(H,Hit));Rows.Add(MakeShared<FJsonValueObject>(Row));
        }
        Out->SetArrayField(TEXT("queries"),Rows);
    }
    TArray<TSharedPtr<FJsonValue>> Fixtures,Vehicles;
    for(TActorIterator<AActor> It(W);It;++It) {
        if(It->Tags.Contains(TEXT("FusionControlledFixture"))) {
            auto J=MakeShared<FJsonObject>();J->SetStringField(TEXT("actor"),It->GetName());J->SetStringField(TEXT("fixture_id"),It->Tags[1].ToString());J->SetObjectField(TEXT("transform"),Pose(It->GetActorTransform()));
            auto* C=Cast<AStaticMeshActor>(*It)->GetStaticMeshComponent();J->SetStringField(TEXT("mesh"),C->GetStaticMesh()->GetPathName());
            J->SetStringField(TEXT("material"),C->GetMaterial(0)->GetPathName());
            J->SetNumberField(TEXT("collision_enabled"),int(C->GetCollisionEnabled()));J->SetNumberField(TEXT("pawn_response"),int(C->GetCollisionResponseToChannel(ECC_Pawn)));
            const auto* B=C->GetStaticMesh()->GetBodySetup();TArray<TSharedPtr<FJsonValue>> Shapes;
            if(B)for(const auto& E:B->AggGeom.BoxElems){auto S=MakeShared<FJsonObject>();S->SetArrayField(TEXT("center_cm"),Vec(E.Center));S->SetArrayField(TEXT("size_cm"),Vec(FVector(E.X,E.Y,E.Z)));Shapes.Add(MakeShared<FJsonValueObject>(S));}
            J->SetArrayField(TEXT("local_collision_boxes"),Shapes);Fixtures.Add(MakeShared<FJsonValueObject>(J));
        } else if(It->GetName()==TEXT("Husky1")||It->GetName()==TEXT("Drone1")) {
            auto J=MakeShared<FJsonObject>();J->SetStringField(TEXT("name"),It->GetName());J->SetObjectField(TEXT("transform"),Pose(It->GetActorTransform()));J->SetArrayField(TEXT("velocity_cm_s"),Vec(It->GetVelocity()));
            TArray<TSharedPtr<FJsonValue>> Parts;TArray<USkeletalMeshComponent*> Components;It->GetComponents<USkeletalMeshComponent>(Components);
            for(auto* C:Components) {
                auto P=MakeShared<FJsonObject>();P->SetStringField(TEXT("name"),C->GetName());P->SetArrayField(TEXT("bounds_center_cm"),Vec(C->Bounds.Origin));P->SetArrayField(TEXT("bounds_extent_cm"),Vec(C->Bounds.BoxExtent));
                auto Wheels=MakeShared<FJsonObject>();for(const FString& Name:{TEXT("CPHusky_Wheel_FL"),TEXT("CPHusky_Wheel_FR"),TEXT("CPHusky_Wheel_BL"),TEXT("CPHusky_Wheel_BR")}) {
                    if(C->DoesSocketExist(FName(*Name)))Wheels->SetObjectField(Name,Pose(C->GetSocketTransform(FName(*Name))));
                }
                P->SetObjectField(TEXT("wheel_bones_world"),Wheels);
                TArray<TSharedPtr<FJsonValue>> Bodies;
                if(auto* Asset=C->GetPhysicsAsset()) {
                    P->SetStringField(TEXT("physics_asset"),Asset->GetPathName());
                    for(const auto& B:Asset->SkeletalBodySetups) {
                        auto Body=MakeShared<FJsonObject>();Body->SetStringField(TEXT("bone"),B->BoneName.ToString());Body->SetObjectField(TEXT("bone_world"),Pose(C->GetSocketTransform(B->BoneName)));
                        TArray<TSharedPtr<FJsonValue>> Boxes,Spheres,Convexes;
                        for(const auto& E:B->AggGeom.BoxElems){auto S=MakeShared<FJsonObject>();S->SetArrayField(TEXT("center_cm"),Vec(E.Center));S->SetArrayField(TEXT("size_cm"),Vec(FVector(E.X,E.Y,E.Z)));S->SetArrayField(TEXT("pitch_yaw_roll_deg"),Vec(FVector(E.Rotation.Pitch,E.Rotation.Yaw,E.Rotation.Roll)));Boxes.Add(MakeShared<FJsonValueObject>(S));}
                        for(const auto& E:B->AggGeom.SphereElems){auto S=MakeShared<FJsonObject>();S->SetArrayField(TEXT("center_cm"),Vec(E.Center));S->SetNumberField(TEXT("radius_cm"),E.Radius);Spheres.Add(MakeShared<FJsonValueObject>(S));}
                        for(const auto& E:B->AggGeom.ConvexElems){auto S=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Vertices;for(auto V:E.VertexData)Vertices.Add(MakeShared<FJsonValueArray>(Vec(V)));S->SetArrayField(TEXT("vertices_cm"),Vertices);S->SetObjectField(TEXT("local_transform"),Pose(E.GetTransform()));Convexes.Add(MakeShared<FJsonValueObject>(S));}
                        Body->SetArrayField(TEXT("boxes"),Boxes);Body->SetArrayField(TEXT("spheres"),Spheres);Body->SetArrayField(TEXT("convexes"),Convexes);Body->SetNumberField(TEXT("unsupported_capsules"),B->AggGeom.SphylElems.Num());Bodies.Add(MakeShared<FJsonValueObject>(Body));
                    }
                }
                P->SetArrayField(TEXT("physics_bodies"),Bodies);Parts.Add(MakeShared<FJsonValueObject>(P));
            }
            J->SetArrayField(TEXT("skeletal_components"),Parts);
            TArray<TSharedPtr<FJsonValue>> StaticParts;TArray<UStaticMeshComponent*> StaticComponents;It->GetComponents<UStaticMeshComponent>(StaticComponents);
            for(auto* C:StaticComponents)if(C->GetStaticMesh()&&C->GetCollisionEnabled()!=ECollisionEnabled::NoCollision) {
                auto S=MakeShared<FJsonObject>();S->SetStringField(TEXT("name"),C->GetName());S->SetStringField(TEXT("mesh"),C->GetStaticMesh()->GetPathName());S->SetObjectField(TEXT("transform"),Pose(C->GetComponentTransform()));S->SetArrayField(TEXT("bounds_center_cm"),Vec(C->Bounds.Origin));S->SetArrayField(TEXT("bounds_extent_cm"),Vec(C->Bounds.BoxExtent));StaticParts.Add(MakeShared<FJsonValueObject>(S));
            }
            J->SetArrayField(TEXT("static_collision_components"),StaticParts);Vehicles.Add(MakeShared<FJsonValueObject>(J));
            TArray<UBoxComponent*> CollisionBoxes;It->GetComponents<UBoxComponent>(CollisionBoxes);TArray<TSharedPtr<FJsonValue>> Added;
            for(auto* C:CollisionBoxes)if(C->GetName()==TEXT("FusionTopPanelCollision")) {
                auto B=MakeShared<FJsonObject>();B->SetStringField(TEXT("name"),C->GetName());B->SetObjectField(TEXT("transform"),Pose(C->GetComponentTransform()));B->SetArrayField(TEXT("half_extents_cm"),Vec(C->GetUnscaledBoxExtent()));B->SetBoolField(TEXT("welded"),C->BodyInstance.WeldParent!=nullptr);Added.Add(MakeShared<FJsonValueObject>(B));
            }
            J->SetArrayField(TEXT("augmented_physical_boxes"),Added);
        }
    }
    Out->SetArrayField(TEXT("fixtures"),Fixtures);Out->SetArrayField(TEXT("vehicles"),Vehicles);
    FJsonSerializer::Serialize(Out,TJsonWriterFactory<>::Create(&Text));const FString Temp=Args[1]+TEXT(".part");
    if(FFileHelper::SaveStringToFile(Text,*Temp))IFileManager::Get().Move(*Args[1],*Temp);
}
}
void ControlledSceneCommand(const TArray<FString>& Args) {
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Args](float){Run(Args);return false;}));
}
