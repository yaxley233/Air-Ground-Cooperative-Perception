// Sensor-side raster range query. No task-camera image or semantic label input.
#pragma once
#include "CoreMinimal.h"
#include "NedTransform.h"
#include "sensors/lidar/LidarSimpleParams.hpp"
#include <atomic>
#include <memory>

class FSurfaceLidar {
public:
    FSurfaceLidar(AActor* Owner, const NedTransform& Ned,
                  const msr::airlib::LidarSimpleParams& Params, int Resolution);
    ~FSurfaceLidar();
    bool Update(const msr::airlib::Pose& Mount, const msr::airlib::Pose& Body,
                std::vector<msr::airlib::real_T>& Points,
                std::vector<std::string>& Labels, std::string& Metadata);
    struct FScan;
    struct FRayTable;
    // Explicit offline trajectory sampling; must be called on a paused game thread.
    std::shared_ptr<FScan> CapturePaused(const FString& Output);
    std::shared_ptr<FScan> CaptureLivePair(uint64 Epoch);
    AActor* GetOwner() const { return Owner.Get(); }
private:
    TWeakObjectPtr<AActor> Owner;
    NedTransform Ned;
    msr::airlib::LidarSimpleParams Params;
    int Resolution;
    std::shared_ptr<const FRayTable> Rays;
    std::atomic_flag Updating = ATOMIC_FLAG_INIT;
    uint64 Sequence=0;
    std::shared_ptr<FScan> Pending;
};
