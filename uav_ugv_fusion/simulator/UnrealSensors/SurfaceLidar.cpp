// Finite angular samples of the rendered first surface, independent of collision.
// The six depth passes share one game-thread world state. They are a snapshot,
// not a rolling scanner. Never wait for the game thread from the physics updater.
#include "SurfaceLidar.h"
#include "Async/Async.h"
#include "Async/ParallelFor.h"
#include "Containers/Ticker.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/SceneCapture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/World.h"
#include "HAL/IConsoleManager.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"
#include "common/ClockFactory.hpp"
#include "Kismet/GameplayStatics.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/ScopeLock.h"
#include "Misc/ScopeExit.h"
#include "Components/SkeletalMeshComponent.h"
#include "ProceduralMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Rendering/SkeletalMeshModel.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include <atomic>
#include <iomanip>
#include <fstream>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace {
TArray<FSurfaceLidar*> ReplaySensors;
FCriticalSection ReplaySensorsLock;
TAutoConsoleVariable<FString> TransportDirectory(TEXT("SurfaceLidar.TransportDirectory"),TEXT(""),TEXT("Opt-in local binary latest-scan directory; use a unique tmpfs directory per run."));
TAutoConsoleVariable<int32> SingleChannelDepth(TEXT("SurfaceLidar.SingleChannelDepth"),0,TEXT("R32F depth-only transport; unchanged float32 range kernel."));
TAutoConsoleVariable<int32> ReuseCapture(TEXT("SurfaceLidar.ReuseCapture"),0,TEXT("Reuse same-resolution sensor capture resources."));
TMap<TWeakObjectPtr<AActor>,TWeakObjectPtr<ASceneCapture2D>> CapturePool;
TAutoConsoleVariable<int32> DumpEpoch(TEXT("SurfaceLidar.DumpEpoch"),0,TEXT("Change to a positive integer to save the next scan of each sensor."));
TAutoConsoleVariable<FString> DumpDirectory(TEXT("SurfaceLidar.DumpDirectory"),TEXT(""),TEXT("Absolute audit output directory; no overwrite."));
const FRotator FaceRotations[6]={FRotator(0,0,0),FRotator(0,90,0),FRotator(0,180,0),FRotator(0,-90,0),FRotator(90,0,0),FRotator(-90,0,0)};
template<class T> bool SaveArray(const FString& Path,const TArray<T>& Data) {
    return FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Data.GetData()),Data.Num()*sizeof(T)),*Path);
}
void PoseJson(std::ostringstream& S,const char* Key,const msr::airlib::Pose& P) {
    S << ",\"" << Key << "\":[" << P.position.x() << "," << P.position.y() << "," << P.position.z()
      << "," << P.orientation.x() << "," << P.orientation.y() << "," << P.orientation.z() << "," << P.orientation.w() << "]";
}
}

struct FSurfaceLidar::FRayTable {
    struct Ray {FVector Direction;double Forward;int Face,X,Y;};
    std::vector<Ray> Samples;
};
struct FSurfaceLidar::FScan {
    std::shared_ptr<const FRayTable> Rays;
    TWeakObjectPtr<AActor> Owner;
    std::unique_ptr<NedTransform> Ned;
    msr::airlib::LidarSimpleParams Params;
    msr::airlib::Pose Mount,Body;
    FTransform Sensor;
    int Resolution=1024,Dump=0;
    uint64 JointEpoch=0,SubmitStart=0,SubmitEnd=0;
    uint64 Sequence=0,StartNs=0,EndNs=0,RequestNs=0,Frame=0;
    double WorldSeconds=0,RequestWall=0;
    std::atomic<bool> Ready{false},PollQueued{false},Cancelled{false};
    bool Failed=false;
    bool PausedReplay=false,SingleChannel=false;
    double CaptureMs=0,ReadbackCopyMs=0,ReadyWall=0;
    FString Out,Error,Transport,SensorName;
    TArray<TUniquePtr<FRHIGPUTextureReadback>> Readbacks;
    TArray<float> Depth[6],CollisionRange;
    std::vector<msr::airlib::real_T> Points;
    std::vector<std::string> Labels;
    std::string Metadata;
};

namespace {
FVector Direction(const FSurfaceLidar::FScan& S,int Column,int Channel) {
    // Full circles exclude the duplicate 360-degree endpoint; partial FOV includes endpoints.
    const auto& P=S.Params;
    const double Width=P.horizontal_FOV_end-P.horizontal_FOV_start;
    const double Denom=FMath::Abs(Width)>=359.999?P.measurement_per_cycle:FMath::Max(1u,P.measurement_per_cycle-1);
    const double H=FMath::DegreesToRadians(P.horizontal_FOV_start+Width*Column/Denom);
    const double V=FMath::DegreesToRadians(P.vertical_FOV_upper+(P.vertical_FOV_lower-P.vertical_FOV_upper)*Channel/FMath::Max(1u,P.number_of_channels-1));
    return FVector(FMath::Cos(V)*FMath::Cos(H),FMath::Cos(V)*FMath::Sin(H),FMath::Sin(V)); // sensor UE
}
void Finish(std::shared_ptr<FSurfaceLidar::FScan> S) {
    const double BuildStart=FPlatformTime::Seconds();
    const int Count=S->Params.measurement_per_cycle*S->Params.number_of_channels;
    S->Points.assign(Count*3,0);S->Labels.assign(Count,"out_of_range");
    TArray<int32> Samples; if(!S->Out.IsEmpty())Samples.SetNumUninitialized(Count*3);
    ParallelFor(Count,[&](int I){
        FVector D;double Forward;int Face,X,Y;
        if(S->SingleChannel && S->Rays){
            const auto& R=S->Rays->Samples[I];D=R.Direction;Forward=R.Forward;Face=R.Face;X=R.X;Y=R.Y;
        }else{
        D=Direction(*S,I/S->Params.number_of_channels,I%S->Params.number_of_channels);
        Face=0;FVector Local;double Best=-1;
        for(int F=0;F<6;++F){const FVector V=FaceRotations[F].UnrotateVector(D);if(V.X>Best){Best=V.X;Local=V;Face=F;}}
        X=FMath::Clamp(FMath::FloorToInt((Local.Y/Local.X+1)*.5*S->Resolution),0,S->Resolution-1);
        Y=FMath::Clamp(FMath::FloorToInt((1-Local.Z/Local.X)*.5*S->Resolution),0,S->Resolution-1);
            Forward=Local.X;
        }
        const float Z=S->Depth[Face][Y*S->Resolution+X];
        const double Range=Z/(100.*Forward);
        if(!S->Out.IsEmpty()){Samples[I*3]=Face;Samples[I*3+1]=X;Samples[I*3+2]=Y;}
        // A missing or beyond-range sample remains an observed no-return, never filled.
        if(FMath::IsFinite(Range)&&Z>=10.&&Range<=S->Params.range){
            S->Points[I*3]=D.X*Range;S->Points[I*3+1]=D.Y*Range;S->Points[I*3+2]=-D.Z*Range;
            S->Labels[I]="render_surface_semantic_unassigned"; // not an actor ID or a class label
        }
    });
    const double BuildMs=(FPlatformTime::Seconds()-BuildStart)*1000;
    std::ostringstream M;M<<std::setprecision(17);
    M<<"{\"schema\":\"hercules-lidar-acquisition-v1\",\"surface_backend\":\"raster_first_surface_v1\","
     <<"\"point_frame\":\"sensor_local_per_chunk\",\"pose_source\":\"simulation_game_thread_body_at_capture\","
     <<"\"timing_model\":\"single_world_snapshot_all_columns\",\"semantic_source\":\"unassigned_separate_supervision_required\","
     <<"\"paused_trajectory_snapshot\":"<<(S->PausedReplay?"true":"false")<<",\"replay_vehicle_geometry\":\""<<(S->PausedReplay?"frozen_asset_reference_lod0":"native_animated")<<"\",\"scan_sequence\":"<<S->Sequence<<",\"render_frame\":"<<S->Frame<<",\"request_stamp_ns\":\""<<S->RequestNs
     <<"\",\"channels\":"<<S->Params.number_of_channels<<",\"columns_per_sweep\":"<<S->Params.measurement_per_cycle
     <<",\"range_m\":"<<S->Params.range<<",\"external\":false,\"face_resolution\":"<<S->Resolution
     <<",\"capture_submit_ms\":"<<S->CaptureMs<<",\"readback_ready_ms\":"<<(S->ReadyWall-S->RequestWall)*1000<<",\"readback_copy_ms\":"<<S->ReadbackCopyMs<<",\"range_build_ms\":"<<BuildMs
     <<",\"depth_format\":\""<<(S->SingleChannel?"R32F_planar_UE_cm":"RGBA32F_planar_UE_cm")<<"\",\"sample_filter\":\"nearest_no_interpolation\",\"near_clip_cm\":10,"
     <<"\"max_pixel_angular_offset_deg\":"<<FMath::RadiansToDegrees(FMath::Atan(FMath::Sqrt(2.)/S->Resolution))
     <<",\"horizontal_fov_deg\":["<<S->Params.horizontal_FOV_start<<","<<S->Params.horizontal_FOV_end
     <<"],\"vertical_fov_deg\":["<<S->Params.vertical_FOV_lower<<","<<S->Params.vertical_FOV_upper
     <<"],\"full_circle_endpoint_exclusive\":true,\"self_vehicle_hidden\":true,\"chunks\":[{\"stamp_start_ns\":\""<<S->StartNs
     <<"\",\"stamp_end_ns\":\""<<S->EndNs<<"\",\"world_start_seconds\":"<<S->WorldSeconds<<",\"world_end_seconds\":"<<S->WorldSeconds;
    if(S->JointEpoch) M << ",\"joint_trigger_ns\":\"" << S->JointEpoch << "\",\"submit_start_ns\":\"" << S->SubmitStart
        << "\",\"submit_end_ns\":\"" << S->SubmitEnd << "\"";
    PoseJson(M,"body_pose_local_ned_gt",S->Body);PoseJson(M,"sensor_mount_pose",S->Mount);
    M<<",\"columns\":[";for(uint32 C=0;C<S->Params.measurement_per_cycle;++C){if(C)M<<",";M<<C;}M<<"]}]}";S->Metadata=M.str();
    if(!S->Out.IsEmpty()){
        bool OK=IFileManager::Get().MakeDirectory(*S->Out,true);
        if(!S->PausedReplay){
            for(int F=0;F<6;++F)OK&=SaveArray(S->Out/FString::Printf(TEXT("face%d_depth_cm.f32"),F),S->Depth[F]);
            OK&=SaveArray(S->Out/TEXT("sample_face_xy.i32"),Samples);
            OK&=SaveArray(S->Out/TEXT("collision_range_m.f32"),S->CollisionRange);
        }
        OK&=FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(S->Points.data()),S->Points.size()*sizeof(msr::airlib::real_T)),*(S->Out/TEXT("points_sensor_ned.f32")));
        OK&=FFileHelper::SaveStringToFile(UTF8_TO_TCHAR(S->Metadata.c_str()),*(S->Out/TEXT("acquisition.json")));
        if(!OK){S->Failed=true;S->Error=TEXT("audit write failed");}
    }
    for(auto& D:S->Depth)D.Empty();
    S->Ready.store(true);
}
void Poll(std::shared_ptr<FSurfaceLidar::FScan> S) {
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([S](float){
        if(S->Ready.load())return false;
        if(S->PollQueued.exchange(true))return true;
        ENQUEUE_RENDER_COMMAND(SurfaceLidarReadback)([S](FRHICommandListImmediate& Cmd){
            for(auto& R:S->Readbacks)if(!R->IsReady()){S->PollQueued.store(false);return;}
            S->ReadyWall=FPlatformTime::Seconds();
            bool OK=true;
            for(int F=0;F<6;++F){
                int32 Pitch=0;const void* Data=S->Readbacks[F]->Lock(Pitch);
                if(Data&&Pitch>=S->Resolution){
                    S->Depth[F].SetNumUninitialized(S->Resolution*S->Resolution);
                    if(S->SingleChannel){for(int Y=0;Y<S->Resolution;++Y)FMemory::Memcpy(S->Depth[F].GetData()+Y*S->Resolution,static_cast<const float*>(Data)+Y*Pitch,S->Resolution*sizeof(float));}
                    else for(int Y=0;Y<S->Resolution;++Y)for(int X=0;X<S->Resolution;++X)S->Depth[F][Y*S->Resolution+X]=static_cast<const FLinearColor*>(Data)[Y*Pitch+X].R;
                }else OK=false;
                if(Data)S->Readbacks[F]->Unlock();
            }
            S->ReadbackCopyMs=(FPlatformTime::Seconds()-S->ReadyWall)*1000;
            S->Readbacks.Empty();
            if(!OK){S->Failed=true;S->Error=TEXT("RGBA32F readback failed");S->Ready.store(true);return;}
            Async(EAsyncExecution::ThreadPool,[S]{Finish(S);});
        });return true;
    }),.005f);
}
void Capture(std::shared_ptr<FSurfaceLidar::FScan> S) {
    S->RequestWall=FPlatformTime::Seconds();
    S->SingleChannel=SingleChannelDepth.GetValueOnGameThread()!=0;
    auto* Owner=S->Owner.Get();auto* W=Owner?Owner->GetWorld():nullptr;
    if(S->Cancelled.load()||!W||W->bIsTearingDown){S->Failed=true;S->Error=TEXT("world or sensor ended");S->Ready.store(true);return;}
    // The Hero clock updater can still enqueue live requests while UE is paused.
    // Paused replay alone owns the render pipeline until the world resumes.
    if(!S->PausedReplay&&UGameplayStatics::IsGamePaused(W)){S->Failed=true;S->Error=TEXT("live range suppressed during paused replay");S->Ready.store(true);return;}
    // Resolve the body on the game thread in the very world state we render.
    // The off-thread request pose can be older after shader work or a long frame.
    S->Transport=TransportDirectory.GetValueOnGameThread();S->SensorName=Owner->GetName();
    S->Body=S->Ned->toLocalNed(Owner->GetActorTransform());
    S->Sensor=S->Ned->fromLocalNed(msr::airlib::VectorMath::add(S->Mount,S->Body));
    S->SubmitStart=msr::airlib::ClockFactory::get()->nowNanos();S->StartNs=S->JointEpoch ? S->JointEpoch : S->SubmitStart;S->Frame=GFrameCounter;S->WorldSeconds=W->GetTimeSeconds();
    static TMap<TWeakObjectPtr<AActor>,int> Dumped;
    const int Epoch=DumpEpoch.GetValueOnGameThread();
    if(!S->PausedReplay&&Epoch>0&&Dumped.FindRef(Owner)!=Epoch&&!DumpDirectory.GetValueOnGameThread().IsEmpty()){
        Dumped.Add(Owner,Epoch);S->Out=DumpDirectory.GetValueOnGameThread()/FString::Printf(TEXT("%s_epoch%d_scan%llu"),*Owner->GetName(),Epoch,S->Sequence);
        if(IFileManager::Get().DirectoryExists(*S->Out)){S->Failed=true;S->Error=TEXT("audit refuses overwrite");S->Ready.store(true);return;}
        const int Count=S->Params.measurement_per_cycle*S->Params.number_of_channels;S->CollisionRange.Init(0,Count);
        FCollisionQueryParams Q(SCENE_QUERY_STAT(SurfaceLidarCompare),true);Q.AddIgnoredActor(Owner);
        ParallelFor(Count,[&](int I){FHitResult Hit;const FVector D=S->Sensor.TransformVectorNoScale(Direction(*S,I/S->Params.number_of_channels,I%S->Params.number_of_channels));
            if(W->LineTraceSingleByChannel(Hit,S->Sensor.GetLocation(),S->Sensor.GetLocation()+D*(S->Params.range*100.),ECC_Visibility,Q))S->CollisionRange[I]=Hit.Distance/100.;});
    }
    const bool Reuse=ReuseCapture.GetValueOnGameThread()!=0&&!S->PausedReplay;
    auto* A=Reuse?CapturePool.FindRef(Owner).Get():nullptr;
    if(A){auto* Target=A->GetCaptureComponent2D()->TextureTarget.Get();
        if(!Target || Target->SizeX!=S->Resolution || Target->RenderTargetFormat!=(S->SingleChannel?RTF_R32f:RTF_RGBA32f)){A->Destroy();A=nullptr;}}
    const bool NewCapture=!A;if(NewCapture)A=W->SpawnActor<ASceneCapture2D>();
    if(Reuse)CapturePool.Add(Owner,A);auto* C=A->GetCaptureComponent2D();
    C->bCaptureEveryFrame=false;C->bCaptureOnMovement=false;C->FOVAngle=90;C->CaptureSource=SCS_SceneDepth;
    C->bOverride_CustomNearClippingPlane=true;C->CustomNearClippingPlane=10;
    C->ShowFlags.SetTemporalAA(false);C->ShowFlags.SetAntiAliasing(false);C->ShowFlags.SetMotionBlur(false);C->ShowFlags.SetDepthOfField(false);C->ShowFlags.SetScreenPercentage(false);
    C->ShowFlags.SetInstancedFoliage(true);C->ShowFlags.SetInstancedGrass(true);C->ShowFlags.SetDynamicShadows(false);C->ShowFlags.SetDecals(false);
    C->HiddenActors.Empty();C->HiddenComponents.Empty();C->HiddenActors.Add(Owner); // ignore only the sensor's own vehicle
    for(TObjectIterator<USkeletalMeshComponent> It;It;++It)
        if(It->GetWorld()==W&&It->ComponentHasTag(TEXT("TrajectoryReplayOriginal")))C->HiddenComponents.Add(*It);
    auto* RT=C->TextureTarget.Get();
    if(NewCapture){RT=NewObject<UTextureRenderTarget2D>(A);RT->RenderTargetFormat=S->SingleChannel?RTF_R32f:RTF_RGBA32f;RT->bForceLinearGamma=true;RT->ClearColor=FLinearColor::Black;RT->InitAutoFormat(S->Resolution,S->Resolution);C->TextureTarget=RT;}
    W->SendAllEndOfFrameUpdates();
    auto* Time=IConsoleManager::Get().FindConsoleVariable(TEXT("r.Test.OverrideTimeMaterialExpressions"));const float Previous=Time->GetFloat();Time->Set(float(S->WorldSeconds));
    for(int F=0;F<6;++F){
        A->SetActorLocationAndRotation(S->Sensor.GetLocation(),S->Sensor.GetRotation()*FaceRotations[F].Quaternion());C->CaptureScene();
        auto R=MakeUnique<FRHIGPUTextureReadback>(TEXT("SurfaceLidarRGBA32F"));auto* Ptr=R.Get();S->Readbacks.Add(MoveTemp(R));
        auto* Resource=RT->GameThread_GetRenderTargetResource();
        ENQUEUE_RENDER_COMMAND(SurfaceLidarCopy)([Resource,Ptr](FRHICommandListImmediate& Cmd){
            Cmd.Transition(FRHITransitionInfo(Resource->GetRenderTargetTexture(),ERHIAccess::Unknown,ERHIAccess::CopySrc));Ptr->EnqueueCopy(Cmd,Resource->GetRenderTargetTexture());
            Cmd.Transition(FRHITransitionInfo(Resource->GetRenderTargetTexture(),ERHIAccess::CopySrc,ERHIAccess::SRVMask));
        });
    }
    FlushRenderingCommands();Time->Set(Previous);if(!Reuse)A->Destroy();
    S->CaptureMs=(FPlatformTime::Seconds()-S->RequestWall)*1000;
    S->SubmitEnd=msr::airlib::ClockFactory::get()->nowNanos();S->EndNs=S->JointEpoch ? S->JointEpoch : S->SubmitEnd;Poll(S);
}
}

FSurfaceLidar::FSurfaceLidar(AActor* InOwner,const NedTransform& InNed,const msr::airlib::LidarSimpleParams& InParams,int InResolution)
:Owner(InOwner),Ned(InNed),Params(InParams),Resolution(InResolution){
    if(Params.external||Params.generate_noise||Resolution<256||Resolution>2048||Params.number_of_channels==0||Params.measurement_per_cycle<2)
        throw std::invalid_argument("Raster surface LiDAR requires internal/no-noise sensor, resolution 256..2048 and valid scan dimensions");
    auto Table=std::make_shared<FRayTable>();FScan Template;Template.Params=Params;Template.Resolution=Resolution;
    const int Count=Params.measurement_per_cycle*Params.number_of_channels;Table->Samples.resize(Count);
    // Sensor parameters are immutable for this instance. Compute exactly the
    // former ray/face/pixel math once; do not approximate reciprocal arithmetic.
    for(int I=0;I<Count;++I){
        const FVector D=Direction(Template,I/Params.number_of_channels,I%Params.number_of_channels);
        int Face=0;FVector Local;double Best=-1;
        for(int F=0;F<6;++F){const FVector V=FaceRotations[F].UnrotateVector(D);if(V.X>Best){Best=V.X;Local=V;Face=F;}}
        const int X=FMath::Clamp(FMath::FloorToInt((Local.Y/Local.X+1)*.5*Resolution),0,Resolution-1);
        const int Y=FMath::Clamp(FMath::FloorToInt((1-Local.Z/Local.X)*.5*Resolution),0,Resolution-1);
        Table->Samples[I]={D,Local.X,Face,X,Y};
    }
    Rays=Table;
    FScopeLock Lock(&ReplaySensorsLock);ReplaySensors.Add(this);
}
FSurfaceLidar::~FSurfaceLidar(){FScopeLock Lock(&ReplaySensorsLock);ReplaySensors.Remove(this);if(Pending)Pending->Cancelled.store(true);}
std::shared_ptr<FSurfaceLidar::FScan> FSurfaceLidar::CapturePaused(const FString& Output){
    check(IsInGameThread());
    auto* A=Owner.Get();if(!A||!UGameplayStatics::IsGamePaused(A->GetWorld()))throw std::runtime_error("Replay requires a paused world");
    auto S=std::make_shared<FScan>();S->Owner=Owner;S->Ned=std::make_unique<NedTransform>(Ned);S->Params=Params;
    S->Rays=Rays;S->Resolution=Resolution;S->Mount=Params.relative_pose;S->PausedReplay=true;S->Out=Output;
    // A separate sequence domain cannot race the normal physics-thread updater.
    static uint64 ReplaySequence=0;S->Sequence=++ReplaySequence;S->RequestNs=msr::airlib::ClockFactory::get()->nowNanos();Capture(S);return S;
}

namespace {
void FreezeReplayVehicleMesh(AActor* Owner){
    static TSet<TWeakObjectPtr<AActor>> Frozen;
    if(Frozen.Contains(Owner))return;
    TArray<USkeletalMeshComponent*> Meshes;Owner->GetComponents(Meshes);
    for(auto* C:Meshes){
        if(!C->IsRegistered()||!C->GetSkeletalMeshAsset())continue;
        auto* Model=C->GetSkeletalMeshAsset()->GetImportedModel();if(!Model||!Model->LODModels.Num())throw std::runtime_error("Vehicle reference mesh has no source LOD");
        const auto& LOD=Model->LODModels[0];TArray<FSoftSkinVertex> Skin;LOD.GetVertices(Skin);
        if(Skin.IsEmpty())throw std::runtime_error("Vehicle reference mesh has no vertices");
        TArray<FVector> Vertices,Normals;TArray<FVector2D> UV;
        for(const auto& V:Skin){Vertices.Add(FVector(V.Position));Normals.Add(FVector(V.TangentZ));UV.Add(FVector2D(V.UVs[0]));}
        auto* Proxy=NewObject<UProceduralMeshComponent>(Owner);Owner->AddInstanceComponent(Proxy);
        Proxy->SetCollisionEnabled(ECollisionEnabled::NoCollision);Proxy->SetWorldTransform(C->GetComponentTransform());
        for(int Section=0;Section<LOD.Sections.Num();++Section){
            const auto& R=LOD.Sections[Section];TArray<int32> Indices;
            for(uint32 I=0;I<R.NumTriangles*3;++I)Indices.Add(LOD.IndexBuffer[R.BaseIndex+I]);
            Proxy->CreateMeshSection(Section,Vertices,Indices,Normals,UV,TArray<FColor>(),TArray<FProcMeshTangent>(),false);
            Proxy->SetMaterial(Section,C->GetMaterial(R.MaterialIndex));
        }
        // Keep the original skin object alive: UE 5.2 can retain its queued
        // transforms after removal/material recreation during paused renders.
        // Replay capture passes hide it explicitly and label swaps skip it.
        C->ComponentTags.Add(TEXT("TrajectoryReplayOriginal"));C->SetComponentTickEnabled(false);
        Proxy->AttachToComponent(Owner->GetRootComponent(),FAttachmentTransformRules::KeepWorldTransform);Proxy->RegisterComponent();
    }
    Owner->SetActorTickEnabled(false);Frozen.Add(Owner);
}
void PausedCaptureNow(const TArray<FString>& Args){
        if(Args.Num()!=1)return;
        FString Text;TSharedPtr<FJsonObject> Request;
        if(!FFileHelper::LoadFileToString(Text,*Args[0])||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Request))return;
        const FString Out=Request->GetStringField(TEXT("output"));
        if(IFileManager::Get().DirectoryExists(*Out)){UE_LOG(LogTemp,Error,TEXT("Paused capture refuses overwrite: %s"),*Out);return;}
        auto Report=MakeShared<FJsonObject>();Report->SetBoolField(TEXT("complete"),false);
        auto SaveReport=[Out,Report](){FString Encoded;FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Encoded));FFileHelper::SaveStringToFile(Encoded,*(Out/TEXT("result.json")));};
        IFileManager::Get().MakeDirectory(*Out,true);
        FScopeLock Lock(&ReplaySensorsLock);
        TArray<FSurfaceLidar*> Selected;TArray<FTransform> Targets;
        const auto Vehicles=Request->GetArrayField(TEXT("vehicles"));
        for(auto V:Vehicles){
            auto J=V->AsObject();FSurfaceLidar* Sensor=nullptr;
            for(auto* S:ReplaySensors)if(S->GetOwner()&&S->GetOwner()->GetName()==J->GetStringField(TEXT("name"))){if(Sensor){Report->SetStringField(TEXT("error"),TEXT("Ambiguous sensor owner"));SaveReport();return;}Sensor=S;}
            auto* A=Sensor?Sensor->GetOwner():nullptr;
            if(!A||!UGameplayStatics::IsGamePaused(A->GetWorld())||A->GetWorld()->GetOutermost()->GetName()!=Request->GetStringField(TEXT("map"))){Report->SetStringField(TEXT("error"),TEXT("Missing sensor, wrong map, or world is not paused"));SaveReport();return;}
            const auto P=J->GetArrayField(TEXT("position_cm"));const auto Q=J->GetArrayField(TEXT("quaternion_xyzw"));
            if(P.Num()!=3||Q.Num()!=4){Report->SetStringField(TEXT("error"),TEXT("Invalid pose dimensions"));SaveReport();return;}
            FTransform T(FQuat(Q[0]->AsNumber(),Q[1]->AsNumber(),Q[2]->AsNumber(),Q[3]->AsNumber()),FVector(P[0]->AsNumber(),P[1]->AsNumber(),P[2]->AsNumber()));
            if(T.ContainsNaN()||!T.GetRotation().IsNormalized()||Selected.Contains(Sensor)){Report->SetStringField(TEXT("error"),TEXT("Nonfinite, nonunit or duplicate replay pose"));SaveReport();return;}
            Selected.Add(Sensor);Targets.Add(T);
        }
        if(Selected.Num()!=2){Report->SetStringField(TEXT("error"),TEXT("Replay requires exactly two vehicle sensors"));SaveReport();return;}
        // Both bodies move before either range render. Physics stays paused.
        // User explicitly excludes historical dynamic state. Freeze each vehicle's
        // current skinned surface once; keep its visual geometry in both sensors.
        for(auto* S:Selected)FreezeReplayVehicleMesh(S->GetOwner());
        for(int I=0;I<Selected.Num();++I)Selected[I]->GetOwner()->SetActorTransform(Targets[I],false,nullptr,ETeleportType::TeleportPhysics);
        Selected[0]->GetOwner()->GetWorld()->SendAllEndOfFrameUpdates();FlushRenderingCommands();
        bool PoseOnly=false;Request->TryGetBoolField(TEXT("pose_only"),PoseOnly);
        if(PoseOnly){Report->SetBoolField(TEXT("complete"),true);Report->SetStringField(TEXT("transport"),TEXT("paused_replay_pose_only"));SaveReport();return;}
        TArray<std::shared_ptr<FSurfaceLidar::FScan>> Scans;
        for(auto* S:Selected)Scans.Add(S->CapturePaused(Out/S->GetOwner()->GetName()));
        FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Scans,Report,SaveReport](float){
            for(auto& S:Scans)if(!S->Ready.load())return true;
            bool OK=true;for(auto& S:Scans)if(S->Failed){OK=false;Report->SetStringField(TEXT("error"),S->Error);}
            Report->SetBoolField(TEXT("complete"),OK);Report->SetStringField(TEXT("transport"),TEXT("paused_native_sensor_export"));SaveReport();return false;
        }),.01f);
}
FAutoConsoleCommand PausedCaptureCommand(TEXT("SurfaceLidar.CapturePaused"),TEXT("Paused trajectory request JSON; uses the live sensor's exact range kernel."),
    FConsoleCommandWithArgsDelegate::CreateLambda([](const TArray<FString>& Args){
        // Match native semantic capture: RPC tasks can run inside render fences.
        // Never issue another render fence from that nested task stack.
        FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Args](float){PausedCaptureNow(Args);return false;}));
    }));
}
bool FSurfaceLidar::Update(const msr::airlib::Pose& Mount,const msr::airlib::Pose& Body,std::vector<msr::airlib::real_T>& Points,std::vector<std::string>& Labels,std::string& Metadata){
    // A game-thread callback and a physics update can overlap. The invocation
    // holding this sensor owns publication until the next scan is scheduled.
    if (Updating.test_and_set(std::memory_order_acquire)) return false;
    ON_SCOPE_EXIT { Updating.clear(std::memory_order_release); };
    bool Published=false;
    if(Pending){
        if(!Pending->Ready.load())return false;
        auto Completed=std::move(Pending);
        if(Completed->Failed){UE_LOG(LogTemp,Error,TEXT("SurfaceLidar rejected scan: %s"),*Completed->Error);}
        else{
            // Atomic local transport of the exact scan also exposed by getLidarData.
            // Bounded one-file-per-sensor storage, no labels or world truth added.
            if(!Completed->Transport.IsEmpty()) {
                const auto& S=*Completed;TArray<uint8> Bytes;
                uint64 Header[4]={0x31303052444c5348ULL,static_cast<uint64>(S.Metadata.size()),static_cast<uint64>(S.Points.size()),sizeof(msr::airlib::real_T)};
                Bytes.Append(reinterpret_cast<const uint8*>(Header),sizeof(Header));
                Bytes.Append(reinterpret_cast<const uint8*>(S.Metadata.data()),S.Metadata.size());
                Bytes.Append(reinterpret_cast<const uint8*>(S.Points.data()),S.Points.size()*sizeof(msr::airlib::real_T));
                const FString Path=S.Transport/(S.SensorName+TEXT(".lidar")),Temp=Path+TEXT(".tmp");
                // std::ofstream never creates parent directories: a late scan
                // cannot recreate a tmpfs directory removed during shutdown.
                std::ofstream File(TCHAR_TO_UTF8(*Temp),std::ios::binary|std::ios::trunc);
                if(File){File.write(reinterpret_cast<const char*>(Bytes.GetData()),Bytes.Num());File.close();
                    if(!File || std::rename(TCHAR_TO_UTF8(*Temp),TCHAR_TO_UTF8(*Path))!=0)
                        UE_LOG(LogTemp,Error,TEXT("SurfaceLiDAR binary publish failed: %s"),*Path);
                }else if(IFileManager::Get().DirectoryExists(*S.Transport))
                    UE_LOG(LogTemp,Error,TEXT("SurfaceLiDAR binary open failed: %s"),*Path);
            }
            Points=MoveTemp(Completed->Points);Labels=MoveTemp(Completed->Labels);Metadata=Completed->Metadata;Published=true;}
    }
    Pending=std::make_shared<FScan>();Pending->Rays=Rays;Pending->Owner=Owner;Pending->Ned=std::make_unique<NedTransform>(Ned);Pending->Params=Params;Pending->Resolution=Resolution;Pending->Mount=Mount;Pending->Body=Body;Pending->Sequence=++Sequence;
    Pending->Sensor=Ned.fromLocalNed(msr::airlib::VectorMath::add(Mount,Body));Pending->RequestNs=msr::airlib::ClockFactory::get()->nowNanos();
    auto S=Pending;AsyncTask(ENamedThreads::GameThread,[S]{Capture(S);});
    return Published;
}

// Diagnostic reads in the original joint shutter, before it submits any depth passes.
#include "SimMode/SimModeBase.h"
#include "api/ApiProvider.hpp"
#include "vehicles/car/api/CarApiBase.hpp"
#include "vehicles/multirotor/api/MultirotorApiBase.hpp"

namespace {
struct FNavigationPoseSample {
    uint64 Frame, Clock;
    msr::airlib::Pose Pose;
};
FCriticalSection NavigationSamplesLock;
TArray<FNavigationPoseSample> NavigationSamples[3];
}

void RecordNavigationPose(int Stage, const msr::airlib::Pose& Pose) {
    FScopeLock Lock(&NavigationSamplesLock);
    auto& Samples = NavigationSamples[Stage];
    if (Samples.Num() == 8) Samples.RemoveAt(0);
    Samples.Add({GFrameCounter, msr::airlib::ClockFactory::get()->nowNanos(), Pose});
}

static bool SaveNavigationStateReads(const FString& Directory, uint64 Epoch) {
    auto* Sim = ASimModeBase::getSimMode();
    if (!Sim || !Sim->getApiProvider()) return false;
    auto* Provider = Sim->getApiProvider();
    auto* Air = static_cast<msr::airlib::MultirotorApiBase*>(Provider->getVehicleApi("Drone1"));
    auto* Ground = static_cast<msr::airlib::CarApiBase*>(Provider->getVehicleApi("Husky1"));
    if (!Air || !Ground) return false;
    const auto Clock = msr::airlib::ClockFactory::get();
    const auto Start = Clock->nowNanos();
    const auto CarState = Ground->getCarState();
    const auto Between = Clock->nowNanos();
    const auto DroneState = Air->getMultirotorState();
    const auto End = Clock->nowNanos();

    std::ostringstream Log;
    Log << std::setprecision(15) << "{\"trigger_ns\":" << Epoch << ",\"frame\":" << GFrameCounter
        << ",\"start_ns\":" << Start << ",\"between_ns\":" << Between << ",\"end_ns\":" << End
        << ",\"ground_stamp\":" << CarState.timestamp << ",\"air_stamp\":" << DroneState.timestamp;
    PoseJson(Log, "ground", CarState.kinematics_estimated.pose);
    PoseJson(Log, "air", DroneState.kinematics_estimated.pose);
    const char* Names[] = {"air_physics_copy", "air_pose_applied", "ground_actor_sample"};
    {
        FScopeLock Lock(&NavigationSamplesLock);
        for (int Stage = 0; Stage < 3; ++Stage) {
            Log << ",\"" << Names[Stage] << "\":[";
            int Count = 0;
            for (const auto& Sample : NavigationSamples[Stage]) {
                if (Count++) Log << ",";
                Log << "{\"frame\":" << Sample.Frame << ",\"clock\":" << Sample.Clock;
                PoseJson(Log, "pose", Sample.Pose);
                Log << "}";
            }
            Log << "]";
        }
    }
    Log << "}";
    return FFileHelper::SaveStringToFile(UTF8_TO_TCHAR(Log.str().c_str()), *(Directory/TEXT("native_poses.json")));
}

// Game-thread bridge between the normal odometry update and the sensor submission.
#include "Vehicles/SkidSteer/SkidVehiclePawnSimApi.h"

namespace {
TFunction<void()> PendingNavigationShutter;
struct FBoundStates {
    uint64 Epoch=0, Frame=0, AirStamp=0, GroundStamp=0, AirCopy=0, GroundSample=0;
    double WorldSeconds=0;
    msr::airlib::Pose Air, Ground;
};
FBoundStates Bound;
TArray<FBoundStates> History;
struct FCarPublication { uint64 Stamp, Sample, Frame; };
TArray<FCarPublication> CarPublications;
}

void RecordCarPublication(uint64 Stamp) {
    FScopeLock Lock(&NavigationSamplesLock);
    if (!NavigationSamples[2].Num()) return;
    const auto& Source=NavigationSamples[2].Last();
    if (CarPublications.Num()==64) CarPublications.RemoveAt(0);
    CarPublications.Add({Stamp,Source.Clock,Source.Frame});
}

AIRSIM_API void QueueNavigationShutter(TFunction<void()>&& Callback) {
    check(IsInGameThread() && !PendingNavigationShutter);
    PendingNavigationShutter=MoveTemp(Callback);
}

void LatchNavigationOdometry(ASimModeBase* Sim) {
    if (!NavigationSamples[0].Num() && NavigationSamples[2].Num() &&
        NavigationSamples[2].Last().Frame == GFrameCounter) {
        auto* Ground=static_cast<SkidVehiclePawnSimApi*>(Sim->getApiProvider()->getVehicleSimApi("Husky1"));
        const auto G=Ground->getFreshNavigationCarState();
        FScopeLock Lock(&NavigationSamplesLock);
        Bound.Frame=GFrameCounter;
        Bound.Ground=G.kinematics_estimated.pose;
        Bound.GroundStamp=G.timestamp;
        Bound.GroundSample=NavigationSamples[2].Last().Clock;
        Bound.Epoch=msr::airlib::ClockFactory::get()->nowNanos();
        Bound.WorldSeconds=Sim->GetWorld()->GetTimeSeconds();
        if (History.Num() == 16) History.RemoveAt(0);
        History.Add(Bound);
        return;
    }
    if (!NavigationSamples[0].Num() || !NavigationSamples[2].Num() ||
        NavigationSamples[0].Last().Frame != GFrameCounter || NavigationSamples[2].Last().Frame != GFrameCounter) return;
    auto* Provider=Sim->getApiProvider();
    auto* Air=static_cast<msr::airlib::MultirotorApiBase*>(Provider->getVehicleApi("Drone1"));
    auto* Ground=static_cast<SkidVehiclePawnSimApi*>(Provider->getVehicleSimApi("Husky1"));
    const auto A=Air->getMultirotorState();
    const auto G=Ground->getFreshNavigationCarState();
    FScopeLock Lock(&NavigationSamplesLock);
    check(NavigationSamples[0].Last().Frame==GFrameCounter && NavigationSamples[2].Last().Frame==GFrameCounter);
    Bound.Frame=GFrameCounter;
    Bound.Air=A.kinematics_estimated.pose; Bound.Ground=G.kinematics_estimated.pose;
    Bound.AirStamp=A.timestamp; Bound.GroundStamp=G.timestamp;
    Bound.AirCopy=NavigationSamples[0].Last().Clock; Bound.GroundSample=NavigationSamples[2].Last().Clock;
    Bound.Epoch=msr::airlib::ClockFactory::get()->nowNanos();
    Bound.WorldSeconds=Sim->GetWorld()->GetTimeSeconds();
    if (History.Num() == 16) History.RemoveAt(0);
    History.Add(Bound);
}

void DispatchNavigationShutter() {
    if (!PendingNavigationShutter) return;
    TFunction<void()> Callback=MoveTemp(PendingNavigationShutter);
    Callback();
    Bound.Epoch=0;
}

AIRSIM_API uint64 BoundNavigationEpoch() {
    return Bound.Frame==GFrameCounter ? Bound.Epoch : 0;
}

static bool SaveBoundOdometry(const FString& Directory, UWorld* World, uint64 Epoch) {
    if (!Epoch || Bound.Epoch!=Epoch || Bound.Frame!=GFrameCounter || World->GetTimeSeconds()!=Bound.WorldSeconds) return false;
    std::ostringstream S;
    S << std::setprecision(16) << "{\"trigger_ns\":" << Epoch << ",\"frame\":" << Bound.Frame
      << ",\"world_s\":" << Bound.WorldSeconds << ",\"dispatch_ns\":" << msr::airlib::ClockFactory::get()->nowNanos()
      << ",\"air_sample_ns\":" << Bound.AirCopy << ",\"ground_sample_ns\":" << Bound.GroundSample
      << ",\"air_read_ns\":" << Bound.AirStamp << ",\"ground_read_ns\":" << Bound.GroundStamp;
    PoseJson(S,"air",Bound.Air); PoseJson(S,"ground",Bound.Ground); S << "}";
    return FFileHelper::SaveStringToFile(UTF8_TO_TCHAR(S.str().c_str()),*(Directory/TEXT("bound_odometry.json")));
}

AIRSIM_API bool SaveExposureWitness(const FString& Directory,const FString& Vehicle,uint64 Epoch) {
    // Ordinary async contract. Record the cache publication's source epoch separately from its return stamp.
    auto* Provider=ASimModeBase::getSimMode()->getApiProvider();
    std::ostringstream S;
    S << std::setprecision(16) << "{\"exposure_ns\":" << Epoch << ",\"frame\":" << GFrameCounter;
    if (Vehicle==TEXT("Drone1")) {
        const auto A=static_cast<msr::airlib::MultirotorApiBase*>(Provider->getVehicleApi("Drone1"))->getMultirotorState();
        FScopeLock Lock(&NavigationSamplesLock);
        if (!NavigationSamples[1].Num() || !NavigationSamples[0].Num()) return false;
        const auto& C=NavigationSamples[0].Last();
        const auto& R=NavigationSamples[1].Last();
        S << ",\"read_ns\":" << A.timestamp << ",\"source_ns\":" << C.Clock << ",\"source_frame\":" << C.Frame
          << ",\"apply_frame\":" << R.Frame;
        PoseJson(S,"ordinary",A.kinematics_estimated.pose); PoseJson(S,"scene_source",C.Pose);
    } else {
        const auto G=static_cast<msr::airlib::CarApiBase*>(Provider->getVehicleApi("Husky1"))->getCarState();
        FScopeLock Lock(&NavigationSamplesLock);
        S << ",\"read_ns\":" << G.timestamp;
        for (int I=CarPublications.Num()-1;I>=0;--I) {
            const auto& C=CarPublications[I];
            if(C.Stamp==G.timestamp) { S << ",\"source_ns\":" << C.Sample << ",\"source_frame\":" << C.Frame; break; }
        }
        PoseJson(S,"ordinary",G.kinematics_estimated.pose);
    }
    S << "}";
    return FFileHelper::SaveStringToFile(UTF8_TO_TCHAR(S.str().c_str()),*(Directory/(Vehicle+TEXT("_witness.json"))));
}

// Called inside the live RGB capture callback, before the game thread advances.
std::shared_ptr<FSurfaceLidar::FScan> FSurfaceLidar::CaptureLivePair(uint64 Epoch) {
    auto Scan = std::make_shared<FScan>();
    Scan->Owner = Owner;
    Scan->Ned = std::make_unique<NedTransform>(Ned);
    Scan->Params = Params;
    Scan->Rays = Rays;
    Scan->Resolution = Resolution;
    Scan->Mount = Params.relative_pose;
    Scan->Sequence = GFrameCounter;
    Scan->RequestNs = Epoch;
    Scan->JointEpoch = Epoch;
    Capture(Scan);
    return Scan;
}

AIRSIM_API bool CaptureNavigationLidars(UWorld* World, const FString& Directory, uint64 Epoch) {
    check(IsInGameThread());
    if (!World || UGameplayStatics::IsGamePaused(World) || !Epoch) return false;
    if (!SaveBoundOdometry(Directory,World,Epoch) || !SaveNavigationStateReads(Directory,Epoch)) return false;
    TArray<std::shared_ptr<FSurfaceLidar::FScan>> Pair;
    const uint64 Frame = GFrameCounter;
    const double Seconds = World->GetTimeSeconds();
    {
        FScopeLock Lock(&ReplaySensorsLock);
        for (const FString& Name : {FString(TEXT("Husky1")), FString(TEXT("Drone1"))}) {
            FSurfaceLidar* Found = nullptr;
            for (auto* Sensor : ReplaySensors) {
                auto* A = Sensor->GetOwner();
                if (A && A->GetWorld() == World && A->GetName() == Name) {
                    if (Found) return false;
                    Found = Sensor;
                }
            }
            if (!Found) return false;
            auto Scan = Found->CaptureLivePair(Epoch);
            if (Scan->Frame != Frame || Scan->WorldSeconds != Seconds || Scan->Failed) return false;
            Pair.Add(Scan);
        }
    }
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Pair,Directory](float) {
        for (auto& Scan : Pair) if (!Scan->Ready.load()) return true;
        bool OK = true;
        for (auto& Scan : Pair) {
            if (Scan->Failed) { OK = false; break; }
            const FString Base = Directory / Scan->SensorName;
            const auto Bytes = TArrayView<const uint8>(reinterpret_cast<const uint8*>(Scan->Points.data()),
                                                       Scan->Points.size()*sizeof(msr::airlib::real_T));
            OK &= FFileHelper::SaveArrayToFile(Bytes, *(Base+TEXT(".f32")));
            OK &= FFileHelper::SaveStringToFile(UTF8_TO_TCHAR(Scan->Metadata.c_str()), *(Base+TEXT(".json")));
        }
        const FString Ready = Directory/TEXT("joint_lidar.ready");
        FFileHelper::SaveStringToFile(OK ? TEXT("complete") : TEXT("failed"), *(Ready+TEXT(".tmp")));
        IFileManager::Get().Move(*Ready, *(Ready+TEXT(".tmp")));
        return false;
    }));
    return true;
}

// Called on the game thread after applying this update to the scene.
AIRSIM_API bool SaveLocalNavigationHistory(const FString& Directory, const FString& Name, uint64 Epoch) {
    if (!Epoch || !History.Num() || History.Last().Frame != GFrameCounter || History.Last().Epoch != Epoch)
        return false;
    const bool Air = Name == TEXT("Drone1");
    if (!Air && Name != TEXT("Husky1")) return false;
    std::ostringstream S;
    S << std::setprecision(16) << "{\"exposure_ns\":" << Epoch << ",\"frame\":" << GFrameCounter
      << ",\"camera_read_ns\":" << msr::airlib::ClockFactory::get()->nowNanos()
      << ",\"samples\":[";
    for (int I=0; I<History.Num(); ++I) {
        if (I) S << ",";
        const auto& X = History[I];
        S << "{\"ns\":" << X.Epoch << ",\"frame\":" << X.Frame
          << ",\"source_ns\":" << (Air ? X.AirCopy : X.GroundSample)
          << ",\"read_ns\":" << (Air ? X.AirStamp : X.GroundStamp);
        PoseJson(S,"pose",Air ? X.Air : X.Ground);
        S << "}";
    }
    S << "]}";
    return FFileHelper::SaveStringToFile(UTF8_TO_TCHAR(S.str().c_str()),*(Directory/TEXT("local_odometry.json")));
}
