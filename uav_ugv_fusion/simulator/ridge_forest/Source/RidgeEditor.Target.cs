using UnrealBuildTool;
public class RidgeEditorTarget : TargetRules {
 public RidgeEditorTarget(TargetInfo Target) : base(Target) {
  Type = TargetType.Editor;
  DefaultBuildSettings = BuildSettingsVersion.V2;
  ExtraModuleNames.Add("Ridge");
 }
}
