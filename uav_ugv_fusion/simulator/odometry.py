"""Copy the five affected vehicle sources into a fresh directory and add odometry callbacks.

Apply the generated files only to an isolated HERCULES project, alongside
the supplied UnrealSensors and RuntimeLabelExport sources.
"""

import argparse
from pathlib import Path
import shutil


def edit(path, old, new):
    src = path.read_text()
    if src.count(old) != 1:
        raise ValueError(f"Expected one source anchor in {path}: {old}")
    path.write_text(src.replace(old, new))


def callbacks(source):
    decl = "extern void RecordNavigationPose(int, const msr::airlib::Pose&);\n"
    air = source / "Vehicles/Multirotor/MultirotorPawnSimApi.cpp"
    anchor = "using namespace msr::airlib;"
    edit(air, anchor, decl + anchor)
    anchor = "    last_phys_pose_ = multirotor_physics_body_->getPose();"
    edit(air, anchor, anchor + "\n    RecordNavigationPose(0,last_phys_pose_);")
    anchor = '    //UAirBlueprintLib::LogMessage(TEXT("Collision (raw) Count:")'
    edit(
        air,
        anchor,
        "    if (!VectorMath::hasNan(last_phys_pose_)) RecordNavigationPose(1,last_phys_pose_);\n"
        + anchor,
    )
    pawn = source / "PawnSimApi.cpp"
    anchor = "void PawnSimApi::updateKinematics(float dt)"
    edit(pawn, anchor, decl + anchor)
    anchor = "    next_kinematics.pose = getPose();"
    edit(
        pawn,
        anchor,
        anchor
        + '\n    if (getPawn()->GetName()==TEXT("Husky1")) RecordNavigationPose(2,next_kinematics.pose);',
    )
    car = source / "Vehicles/SkidSteer/SkidVehiclePawnSimApi.h"
    anchor = "\tvirtual void updateRendering(float dt) override;"
    edit(
        car,
        anchor,
        anchor
        + "\n    msr::airlib::CarApiBase::CarState getFreshNavigationCarState() const { return pawn_api_->getCarState(); }",
    )
    car = source / "Vehicles/SkidSteer/SkidVehiclePawnApi.cpp"
    anchor = "void SkidVehiclePawnApi::update(float delta)"
    edit(car, anchor, "extern void RecordCarPublication(uint64);\n" + anchor)
    edit(
        car,
        "vehicle_api_->updateCarState(getCarState());",
        "const auto State=getCarState();\n    RecordCarPublication(State.timestamp);\n    vehicle_api_->updateCarState(State);",
    )
    world = source / "SimMode/SimModeWorldBase.cpp"
    anchor = "void ASimModeWorldBase::Tick(float DeltaSeconds)"
    edit(
        world,
        anchor,
        "extern void LatchNavigationOdometry(ASimModeBase*);\nextern void DispatchNavigationShutter();\n"
        + anchor,
    )
    edit(
        world,
        "        physics_world_->unlock();",
        "        LatchNavigationOdometry(this);\n        physics_world_->unlock();",
    )
    edit(
        world,
        "    Super::Tick(DeltaSeconds);",
        "    DispatchNavigationShutter();\n    Super::Tick(DeltaSeconds);",
    )


FILES = [
    "Vehicles/Multirotor/MultirotorPawnSimApi.cpp",
    "PawnSimApi.cpp",
    "Vehicles/SkidSteer/SkidVehiclePawnSimApi.h",
    "Vehicles/SkidSteer/SkidVehiclePawnApi.cpp",
    "SimMode/SimModeWorldBase.cpp",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Original Plugins/AirSim/Source directory"
    )
    parser.add_argument(
        "output", type=Path, help="New directory for just the patched files"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source / name, dest)
    callbacks(args.output)


if __name__ == "__main__":
    main()
