using UnrealBuildTool;
public class Ridge : ModuleRules {
 public Ridge(ReadOnlyTargetRules Target) : base(Target) {
  PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
  PublicDependencyModuleNames.AddRange(new string[] {"Core","CoreUObject","Engine","UnrealEd","Landscape","PhysicsCore"});
 }
}
