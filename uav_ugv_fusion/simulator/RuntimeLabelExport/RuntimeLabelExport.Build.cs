using UnrealBuildTool;
public class RuntimeLabelExport : ModuleRules {
    public RuntimeLabelExport(ReadOnlyTargetRules Target) : base(Target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] {"Core", "CoreUObject", "Engine", "RenderCore", "RHI", "Json", "Landscape", "UnrealEd", "ImageWrapper", "ImageCore"});
        PrivateDependencyModuleNames.Add("AirSim");
        PrivateDependencyModuleNames.AddRange(new string[] {"PhysicsCore", "Chaos", "ChaosVehicles", "MeshDescription", "StaticMeshDescription"});
    }
}
