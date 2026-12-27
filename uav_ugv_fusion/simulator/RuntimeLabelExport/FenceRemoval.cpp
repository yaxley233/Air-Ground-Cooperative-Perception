// User-requested natural scene variant. Source maps/assets are never saved.
// Remove only fence mesh components, including streamed/instanced components.
#include "FenceRemoval.h"
#include "CoreMinimal.h"
#include "Containers/Ticker.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "UObject/UObjectIterator.h"
#include "HAL/IConsoleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

namespace {
FTSTicker::FDelegateHandle TickHandle;
IConsoleObject* Command = nullptr;
bool Enabled = true;
TArray<TSharedPtr<FJsonValue>> Removed;
int Passes = 0;
bool NonFenceUnchanged = true;
TArray<FString> NonFenceComponents() {
    TArray<FString> Result;
    for (TObjectIterator<UStaticMeshComponent> It; It; ++It) {
        auto* C = *It;
        if (!IsValid(C) || !C->IsRegistered() || !C->GetWorld() ||
            (C->GetWorld()->WorldType != EWorldType::Game && C->GetWorld()->WorldType != EWorldType::PIE)) continue;
        if (C->GetStaticMesh() && C->GetStaticMesh()->GetPathName().Contains(TEXT("/Props/Fence_"))) continue;
        Result.Add(C->GetPathName());
    }
    Result.Sort(); return Result;
}
bool IsFence(UStaticMeshComponent* C) {
    return IsValid(C) && C->IsRegistered() && C->GetStaticMesh() &&
        C->GetWorld() && (C->GetWorld()->WorldType == EWorldType::Game ||
        C->GetWorld()->WorldType == EWorldType::PIE) &&
        C->GetStaticMesh()->GetPathName().Contains(TEXT("/Props/Fence_"));
}
TSharedRef<FJsonObject> Describe(UStaticMeshComponent* C) {
    auto J = MakeShared<FJsonObject>();
    J->SetStringField(TEXT("component"), C->GetPathName());
    J->SetStringField(TEXT("actor"), C->GetOwner() ? C->GetOwner()->GetName() : TEXT(""));
    J->SetStringField(TEXT("mesh"), C->GetStaticMesh()->GetPathName());
    auto* I = Cast<UInstancedStaticMeshComponent>(C);
    J->SetNumberField(TEXT("instances"), I ? I->GetInstanceCount() : 1);
    J->SetNumberField(TEXT("collision_enabled"), int(C->GetCollisionEnabled()));
    J->SetBoolField(TEXT("visible"), C->IsVisible());
    auto V = C->Bounds.Origin;
    J->SetArrayField(TEXT("center_cm"), {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)});
    V = C->Bounds.BoxExtent;
    J->SetArrayField(TEXT("half_extents_cm"), {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)});
    return J;
}
bool Apply(float) {
    if (!Enabled) return true;
    TArray<UStaticMeshComponent*> Matches;
    for (TObjectIterator<UStaticMeshComponent> It; It; ++It) if (IsFence(*It)) Matches.Add(*It);
    auto Before = Matches.Num() ? NonFenceComponents() : TArray<FString>();
    for (auto* C : Matches) {
        auto J = Describe(C);
        C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        C->SetVisibility(false, true);
        C->DestroyComponent();
        J->SetBoolField(TEXT("registered_after"), C->IsRegistered());
        J->SetNumberField(TEXT("collision_after"), int(C->GetCollisionEnabled()));
        Removed.Add(MakeShared<FJsonValueObject>(J));
    }
    if (Matches.Num()) NonFenceUnchanged &= Before == NonFenceComponents();
    ++Passes;
    return true;
}
void Status(const TArray<FString>& Args) {
    if (Args.Num() < 1 || Args.Num() > 2 || FPaths::FileExists(Args[0])) return;
    if (Args.Num() == 2 && Args[1] == TEXT("enable")) { Enabled = true; Apply(0); }
    auto J = MakeShared<FJsonObject>();
    J->SetStringField(TEXT("schema"), TEXT("fusion-fence-removal-v1"));
    J->SetBoolField(TEXT("enabled"), Enabled);
    J->SetBoolField(TEXT("nonfence_unchanged_during_removal"), NonFenceUnchanged);
    J->SetStringField(TEXT("mesh_contains"), TEXT("/Props/Fence_"));
    J->SetNumberField(TEXT("passes"), Passes);
    J->SetArrayField(TEXT("removed"), Removed);
    TArray<TSharedPtr<FJsonValue>> Remaining;
    int Natural = 0, Maze = 0;
    for (TObjectIterator<UStaticMeshComponent> It; It; ++It) {
        auto* C = *It;
        if (!IsValid(C) || !C->IsRegistered() || !C->GetWorld() ||
            (C->GetWorld()->WorldType != EWorldType::Game && C->GetWorld()->WorldType != EWorldType::PIE)) continue;
        if (IsFence(C)) Remaining.Add(MakeShared<FJsonValueObject>(Describe(C)));
        else ++Natural;
        if (C->GetOwner() && C->GetOwner()->GetName().Contains(TEXT("FusionFixture_maze"))) ++Maze;
    }
    J->SetArrayField(TEXT("remaining"), Remaining);
    J->SetNumberField(TEXT("nonfence_components"), Natural);
    J->SetNumberField(TEXT("maze_components"), Maze);
    FString Text; FJsonSerializer::Serialize(J, TJsonWriterFactory<>::Create(&Text));
    FFileHelper::SaveStringToFile(Text, *Args[0]);
}
}
void StartFenceRemoval() {
    Enabled = !FParse::Param(FCommandLine::Get(), TEXT("FusionKeepFences"));
    TickHandle = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateStatic(&Apply), .1f);
    Command = IConsoleManager::Get().RegisterConsoleCommand(TEXT("LabelAudit.FencePolicy"),
        TEXT("Export fence removal evidence to new JSON path; optional enable"),
        FConsoleCommandWithArgsDelegate::CreateStatic(&Status), ECVF_Default);
}
void StopFenceRemoval() {
    FTSTicker::GetCoreTicker().RemoveTicker(TickHandle);
    if (Command) IConsoleManager::Get().UnregisterConsoleObject(Command);
    Removed.Empty();
}
