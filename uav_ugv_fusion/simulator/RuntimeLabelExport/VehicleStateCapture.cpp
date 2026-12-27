#include "VehicleStateCapture.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Engine/SkeletalMesh.h"
#include "Components/SkeletalMeshComponent.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/BodyInstance.h"
#include "ChaosWheeledVehicleMovementComponent.h"
#include "ChaosVehicleWheel.h"
#include "AirSim.h"
#include "PhysicalMaterials/PhysicalMaterial.h"
#include "Components/SplineMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialParameterCollection.h"
#include "Materials/MaterialParameterCollectionInstance.h"

namespace {
using J=TSharedPtr<FJsonObject>;
using A=TArray<TSharedPtr<FJsonValue>>;
A Vec(const FVector& V) {return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};}
J Pose(const FTransform& T) {
    auto R=MakeShared<FJsonObject>();R->SetArrayField(TEXT("position_cm"),Vec(T.GetLocation()));
    R->SetArrayField(TEXT("scale"),Vec(T.GetScale3D()));auto Q=T.GetRotation();
    R->SetArrayField(TEXT("quaternion_xyzw"),{MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)});return R;
}
J SceneSources(UWorld* World) {
    auto R=MakeShared<FJsonObject>();bool Complete=true;A Splines,Movable;
    R->SetStringField(TEXT("schema"),TEXT("native-scene-frame-sources-v1"));
    R->SetNumberField(TEXT("world_seconds"),World->GetTimeSeconds());
    R->SetNumberField(TEXT("real_seconds"),World->GetRealTimeSeconds());
    auto* Collection=LoadObject<UMaterialParameterCollection>(nullptr,TEXT("/Game/RuralAustralia/Presets/MPC_GlobalWind.MPC_GlobalWind"));
    auto Wind=MakeShared<FJsonObject>();
    auto* Instance=Collection?World->GetParameterCollectionInstance(Collection):nullptr;
    Wind->SetStringField(TEXT("collection"),Collection?Collection->GetPathName():TEXT(""));
    auto Scalars=MakeShared<FJsonObject>();auto Vectors=MakeShared<FJsonObject>();
    Complete&=Instance!=nullptr;
    if(Instance) {
        for(const auto& P:Collection->ScalarParameters) {float V=0;bool OK=Instance->GetScalarParameterValue(P.ParameterName,V)&&FMath::IsFinite(V);Complete&=OK;if(OK)Scalars->SetNumberField(P.ParameterName.ToString(),V);}
        for(const auto& P:Collection->VectorParameters) {FLinearColor V;bool OK=Instance->GetVectorParameterValue(P.ParameterName,V);Complete&=OK;if(OK)Vectors->SetArrayField(P.ParameterName.ToString(),{MakeShared<FJsonValueNumber>(V.R),MakeShared<FJsonValueNumber>(V.G),MakeShared<FJsonValueNumber>(V.B),MakeShared<FJsonValueNumber>(V.A)});}
    }
    Wind->SetObjectField(TEXT("scalars"),Scalars);Wind->SetObjectField(TEXT("vectors"),Vectors);R->SetObjectField(TEXT("wind"),Wind);
    for(TObjectIterator<UStaticMeshComponent> It;It;++It) {
        auto* C=*It;if(C->GetWorld()!=World||!C->IsRegistered()||!C->GetStaticMesh())continue;
        auto* Owner=C->GetOwner();if(Owner&&(Owner->GetName()==TEXT("Husky1")||Owner->GetName()==TEXT("Drone1")))continue;
        auto* S=Cast<USplineMeshComponent>(C);
        // Instance-local placements are preserved by the static export / native
        // streamed lifecycle journal. Do not flatten them into component poses.
        if(!S&&(C->Mobility==EComponentMobility::Static||Cast<UInstancedStaticMeshComponent>(C)))continue;
        auto P=MakeShared<FJsonObject>();P->SetStringField(TEXT("component"),C->GetPathName());
        P->SetStringField(TEXT("actor"),Owner?Owner->GetPathName():TEXT(""));P->SetStringField(TEXT("mesh"),C->GetStaticMesh()->GetPathName());
        P->SetObjectField(TEXT("world_transform"),Pose(C->GetComponentTransform()));P->SetNumberField(TEXT("mobility"),int(C->Mobility));
        P->SetBoolField(TEXT("simulating_physics"),C->IsSimulatingPhysics());P->SetNumberField(TEXT("collision_enabled"),int(C->GetCollisionEnabled()));
        P->SetNumberField(TEXT("pawn_response"),int(C->GetCollisionResponseToChannel(ECC_Pawn)));
        P->SetArrayField(TEXT("component_velocity_cm_s"),Vec(C->GetComponentVelocity()));
        if(S) {
            const auto V2=[](const FVector2D& V)->A{return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y)};};
            P->SetArrayField(TEXT("start_position_cm"),Vec(S->GetStartPosition()));P->SetArrayField(TEXT("end_position_cm"),Vec(S->GetEndPosition()));
            P->SetArrayField(TEXT("start_tangent_cm"),Vec(S->GetStartTangent()));P->SetArrayField(TEXT("end_tangent_cm"),Vec(S->GetEndTangent()));
            P->SetArrayField(TEXT("start_scale"),V2(S->GetStartScale()));P->SetArrayField(TEXT("end_scale"),V2(S->GetEndScale()));
            P->SetArrayField(TEXT("start_offset_cm"),V2(S->GetStartOffset()));P->SetArrayField(TEXT("end_offset_cm"),V2(S->GetEndOffset()));
            P->SetNumberField(TEXT("start_roll_rad"),S->GetStartRoll());P->SetNumberField(TEXT("end_roll_rad"),S->GetEndRoll());
            P->SetArrayField(TEXT("spline_up_dir"),Vec(S->GetSplineUpDir()));P->SetNumberField(TEXT("forward_axis"),int(S->GetForwardAxis()));
            P->SetNumberField(TEXT("boundary_min"),S->GetBoundaryMin());P->SetNumberField(TEXT("boundary_max"),S->GetBoundaryMax());
            P->SetBoolField(TEXT("smooth_interp_roll_scale"),S->bSmoothInterpRollScale);Splines.Add(MakeShared<FJsonValueObject>(P));
        }else Movable.Add(MakeShared<FJsonValueObject>(P));
    }
    R->SetArrayField(TEXT("splines"),Splines);R->SetArrayField(TEXT("movable_mesh_components"),Movable);
    R->SetBoolField(TEXT("complete"),Complete&&Splines.Num()>0);
    R->SetStringField(TEXT("limits"),TEXT("Current Hero map sources at image callbacks; instance-local placements use separate static/lifecycle records. No unsampled trajectory, Niagara particle state, per-vertex WPO or arbitrary rerender guarantee."));
    return R;
}
}
J CaptureVehicleSources(UWorld* World) {
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("schema"),TEXT("native-vehicle-sources-v1"));
    R->SetNumberField(TEXT("world_seconds"),World->GetTimeSeconds());
    R->SetStringField(TEXT("engine_frame"),LexToString(GFrameCounter));
    R->SetStringField(TEXT("airlib_ns_before"),LexToString(GetAirSimSensorClockNanos()));
    R->SetNumberField(TEXT("engine_monotonic_before"),FPlatformTime::Seconds());
    R->SetStringField(TEXT("scope"),TEXT("Game-thread component-space animation cache, native body external poses, and last consumed Chaos wheel output. Sampled in RGB callback without forcing simulation/animation; not physics substep synchronization or full-rate telemetry."));
    A Vehicles;bool Complete=true;int HuskyCount=0;
    for(TActorIterator<AActor> It(World);It;++It) {
        if(It->GetName()!=TEXT("Husky1")&&It->GetName()!=TEXT("Drone1"))continue;
        auto V=MakeShared<FJsonObject>();V->SetStringField(TEXT("name"),It->GetName());
        V->SetStringField(TEXT("actor"),It->GetPathName());V->SetStringField(TEXT("class"),It->GetClass()->GetPathName());
        V->SetObjectField(TEXT("actor_world"),Pose(It->GetActorTransform()));
        A Components;TArray<UPrimitiveComponent*> Primitives;It->GetComponents(Primitives);
        for(auto* C:Primitives) {
            if(!C->IsRegistered())continue;
            auto P=MakeShared<FJsonObject>();P->SetStringField(TEXT("component"),C->GetPathName());
            P->SetStringField(TEXT("class"),C->GetClass()->GetPathName());P->SetObjectField(TEXT("component_world"),Pose(C->GetComponentTransform()));
            P->SetNumberField(TEXT("collision_enabled"),int(C->GetCollisionEnabled()));P->SetNumberField(TEXT("pawn_response"),int(C->GetCollisionResponseToChannel(ECC_Pawn)));
            if(auto* S=Cast<USkeletalMeshComponent>(C)) {
                auto* Mesh=S->GetSkeletalMeshAsset();auto* Physics=S->GetPhysicsAsset();
                P->SetStringField(TEXT("mesh"),Mesh?Mesh->GetPathName():TEXT(""));
                P->SetStringField(TEXT("physics_asset"),Physics?Physics->GetPathName():TEXT(""));
                P->SetNumberField(TEXT("bone_revision"),S->GetBoneTransformRevisionNumber());
                A Bones,Bodies;const auto& Transforms=S->GetComponentSpaceTransforms();
                for(int i=0;i<Transforms.Num();++i) {
                    auto B=MakeShared<FJsonObject>();B->SetNumberField(TEXT("index"),i);B->SetStringField(TEXT("name"),S->GetBoneName(i).ToString());
                    B->SetObjectField(TEXT("component_space"),Pose(Transforms[i]));
                    B->SetObjectField(TEXT("world"),Pose(Transforms[i]*C->GetComponentTransform()));
                    Bones.Add(MakeShared<FJsonValueObject>(B));
                }
                if(Physics)for(int i=0;i<Physics->SkeletalBodySetups.Num();++i) {
                    auto* Setup=Physics->SkeletalBodySetups[i].Get();auto* Body=S->GetBodyInstance(Setup->BoneName,false);
                    auto B=MakeShared<FJsonObject>();B->SetNumberField(TEXT("physics_asset_body_index"),i);
                    B->SetStringField(TEXT("bone"),Setup->BoneName.ToString());
                    B->SetNumberField(TEXT("bone_index"),S->GetBoneIndex(Setup->BoneName));
                    const bool Valid=Body&&Body->IsValidBodyInstance();B->SetBoolField(TEXT("valid"),Valid);
                    if(Valid) {
                        B->SetObjectField(TEXT("world"),Pose(Body->GetUnrealWorldTransform()));
                        B->SetArrayField(TEXT("linear_velocity_cm_s"),Vec(Body->GetUnrealWorldVelocity()));
                        B->SetArrayField(TEXT("angular_velocity_rad_s"),Vec(Body->GetUnrealWorldAngularVelocityInRadians()));
                        B->SetBoolField(TEXT("simulating"),Body->IsInstanceSimulatingPhysics());
                        B->SetNumberField(TEXT("collision_enabled"),int(Body->GetCollisionEnabled()));
                    }
                    Complete&=Valid;Bodies.Add(MakeShared<FJsonValueObject>(B));
                }
                P->SetArrayField(TEXT("bones"),Bones);P->SetArrayField(TEXT("bodies"),Bodies);
                if(It->GetName()==TEXT("Husky1"))Complete&=Mesh&&Physics&&Bones.Num()>0&&Bodies.Num()>0;
            }
            Components.Add(MakeShared<FJsonValueObject>(P));
        }
        V->SetArrayField(TEXT("components"),Components);
        if(It->GetName()==TEXT("Husky1")) {
            ++HuskyCount;auto* M=It->FindComponentByClass<UChaosWheeledVehicleMovementComponent>();A Wheels;
            if(M)for(int i=0;i<M->Wheels.Num();++i) {
                auto* Wheel=M->Wheels[i].Get();auto W=MakeShared<FJsonObject>();W->SetNumberField(TEXT("index"),i);
                bool Valid=Wheel&&M->WheelSetups.IsValidIndex(i)&&i<M->GetNumWheels()&&M->PhysicsVehicleOutput()&&M->PhysicsVehicleOutput()->Wheels.IsValidIndex(i);
                if(Valid) {
                    const auto& S=M->GetWheelState(i);Valid&=S.bIsValid;
                    W->SetStringField(TEXT("bone"),M->WheelSetups[i].BoneName.ToString());
                    W->SetStringField(TEXT("wheel_class"),Wheel->GetClass()->GetPathName());
                    W->SetArrayField(TEXT("location_cm"),Vec(Wheel->Location));W->SetArrayField(TEXT("velocity_cm_s"),Vec(Wheel->Velocity));
                    W->SetNumberField(TEXT("rotation_angle_deg"),Wheel->GetRotationAngle());
                    W->SetNumberField(TEXT("steer_angle_deg"),Wheel->GetSteerAngle());
                    W->SetNumberField(TEXT("angular_velocity_rad_s"),Wheel->GetWheelAngularVelocity());
                    W->SetNumberField(TEXT("suspension_offset_cm"),Wheel->GetSuspensionOffset());
                    W->SetNumberField(TEXT("radius_cm"),Wheel->GetWheelRadius());
                    W->SetBoolField(TEXT("in_contact"),S.bInContact);W->SetArrayField(TEXT("contact_point_cm"),Vec(S.ContactPoint));
                    W->SetArrayField(TEXT("hit_location_cm"),Vec(S.HitLocation));
                    W->SetNumberField(TEXT("normalized_suspension_length"),S.NormalizedSuspensionLength);
                    W->SetNumberField(TEXT("spring_force"),S.SpringForce);
                    W->SetNumberField(TEXT("slip_angle"),S.SlipAngle);W->SetNumberField(TEXT("slip_magnitude"),S.SlipMagnitude);
                    W->SetBoolField(TEXT("slipping"),S.bIsSlipping);W->SetBoolField(TEXT("skidding"),S.bIsSkidding);
                    W->SetNumberField(TEXT("skid_magnitude"),S.SkidMagnitude);W->SetArrayField(TEXT("skid_normal"),Vec(S.SkidNormal));
                    W->SetNumberField(TEXT("drive_torque"),S.DriveTorque);W->SetNumberField(TEXT("brake_torque"),S.BrakeTorque);
                    W->SetBoolField(TEXT("abs_active"),S.bABSActivated);
                    W->SetStringField(TEXT("contact_material"),S.PhysMaterial.IsValid()?S.PhysMaterial->GetPathName():TEXT(""));
                }
                W->SetBoolField(TEXT("valid"),Valid);Complete&=Valid;Wheels.Add(MakeShared<FJsonValueObject>(W));
            }
            Complete&=Wheels.Num()==4;V->SetArrayField(TEXT("wheels"),Wheels);
        }
        Vehicles.Add(MakeShared<FJsonValueObject>(V));
    }
    auto Scene=SceneSources(World);R->SetObjectField(TEXT("scene_sources"),Scene);Complete&=Scene->GetBoolField(TEXT("complete"));
    R->SetArrayField(TEXT("vehicles"),Vehicles);R->SetBoolField(TEXT("complete"),Complete&&HuskyCount==1&&Vehicles.Num()==2);
    R->SetNumberField(TEXT("engine_monotonic_after"),FPlatformTime::Seconds());
    R->SetStringField(TEXT("airlib_ns_after"),LexToString(GetAirSimSensorClockNanos()));return R;
}
