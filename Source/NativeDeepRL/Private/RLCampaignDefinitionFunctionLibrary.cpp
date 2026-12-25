// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

#include "RLCampaignDefinitionFunctionLibrary.h"

#include "Engine/DataTable.h"
#include "Engine/UserDefinedEnum.h"
#include "HAL/FileManager.h"
#include "Serialization/Csv/CsvParser.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "RLPresetFunctionLibrary.h"
#include "RLGridMapFunctionLibrary.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Internationalization/Regex.h"
#include "UObject/Package.h"
#include "UObject/UnrealType.h"

namespace
{
	using JObject = TSharedPtr<FJsonObject>;
	constexpr double DefaultRate = 30.0;
	FString Key(const FString& Text)
	{
		FString Out; for (TCHAR C : Text) if (FChar::IsAlnum(C)) Out.AppendChar(FChar::ToLower(C));
		return Out;
	}
	FString Field(const JObject& O, const FString& Name)
	{
		if (O) for (const auto& P : O->Values) if (Key(FString(*P.Key)) == Key(Name)) return FString(*P.Key);
		return Name;
	}
	TSharedPtr<FJsonValue> Value(const JObject& O, const FString& Name)
	{
		return O ? O->TryGetField(Field(O,Name)) : nullptr;
	}
	JObject Object(const JObject& O, const FString& Name)
	{
		auto V=Value(O,Name); return V && V->Type==EJson::Object ? V->AsObject() : nullptr;
	}
	double Number(const JObject& O, const FString& Name, double Fallback=0)
	{
		double N; auto V=Value(O,Name); return V && V->TryGetNumber(N) ? N : Fallback;
	}
	FString String(const JObject& O, const FString& Name)
	{
		FString S; auto V=Value(O,Name); if(V) V->TryGetString(S); return S;
	}
	bool Boolean(const JObject& O, const FString& Name, bool Fallback=false)
	{
		bool B; auto V=Value(O,Name); return V && V->TryGetBool(B) ? B : Fallback;
	}
	TArray<TSharedPtr<FJsonValue>> Array(const JObject& O, const FString& Name)
	{
		auto V=Value(O,Name); return V && V->Type==EJson::Array ? V->AsArray() : TArray<TSharedPtr<FJsonValue>>();
	}
	JObject Parse(const FString& Text)
	{
		JObject O; FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),O); return O;
	}
	FString Json(const JObject& O)
	{
		FString Text; if(O) FJsonSerializer::Serialize(O.ToSharedRef(),TJsonWriterFactory<>::Create(&Text)); return Text;
	}
	FString Hash(const FString& Text)
	{
		FTCHARToUTF8 Bytes(*Text); FSHAHash H; FSHA1::HashBuffer(Bytes.Get(),Bytes.Length(),H.Hash); return H.ToString().ToLower();
	}
	bool SafeName(const FString& S)
	{
		return !S.IsEmpty() && S.Len()<200 && S==FPaths::GetCleanFilename(S)
			&& !S.Contains(TEXT("..")) && !S.Contains(TEXT(":")) && !S.Contains(TEXT("\\"));
	}
	bool WriteNew(const FString& Path, const FString& Text, FString& Error)
	{
		IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true);
		if(!FFileHelper::SaveStringToFile(Text,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,
			&IFileManager::Get(),FILEWRITE_NoReplaceExisting))
		{ Error=TEXT("Could not create campaign file: ")+Path; return false; }
		return true;
	}
	FString SessionPath(const FString& Id)
	{
		return FPaths::ProjectSavedDir()/TEXT("Campaigns")/(Id+TEXT(".definition.json"));
	}
	JObject RowJson(const UDataTable* Table, FName Name)
	{
		if(!Table || !Table->GetRowStruct()) return nullptr;
		const uint8* const* Data=Table->GetRowMap().Find(Name); if(!Data) return nullptr;
		FString Text; return URLPresetFunctionLibrary::StructToJsonNative(Table->GetRowStruct(),*Data,Text) ? Parse(Text) : nullptr;
	}
	bool PositiveInteger(double N) { return FMath::IsFinite(N) && N>0 && N<=MAX_int32 && FMath::FloorToDouble(N)==N; }
	// ImportText silently defaults legacy enum tokens inside nested user-defined structs.
	// Resolve each token against its own property schema before Unreal imports the CSV.
	bool NormalizeEnums(const FProperty* Property, FString& Text, FString& Error)
	{
		const FProperty* Inner=Property;
		if(const auto* A=CastField<FArrayProperty>(Property)) Inner=A->Inner;
		if(const auto* S=CastField<FStructProperty>(Inner))
		{
			for(TFieldIterator<FProperty> It(S->Struct);It;++It) if(!NormalizeEnums(*It,Text,Error)) return false;
			return true;
		}
		const UEnum* Enum=nullptr;
		if(const auto* E=CastField<FEnumProperty>(Inner)) Enum=E->GetEnum();
		if(const auto* B=CastField<FByteProperty>(Inner)) Enum=B->Enum;
		if(!Enum) return true;
		const FRegexPattern Pattern(TEXT("\\b")+Property->GetName()+TEXT("=(\\([^()]*\\)|[^,()]+)"));
		FRegexMatcher Match(Pattern,Text); FString Updated; int32 End=0;
		while(Match.FindNext())
		{
			const FString Original=Match.GetCaptureGroup(1);
			FString Body=Original; const bool IsArray=Body.RemoveFromStart(TEXT("(")); if(IsArray) Body.RemoveFromEnd(TEXT(")"));
			TArray<FString> Tokens; Body.ParseIntoArray(Tokens,TEXT(","),true);
			for(FString& Token:Tokens)
			{
				Token=Token.TrimStartAndEnd().TrimQuotes();
				// Historical campaign CSVs encoded stop units by ordinal, while UDE internal
				// NewEnumerator names were subsequently reordered. Use their documented order.
				if(Enum->GetName()==TEXT("E_RLStopUnit") && Token.StartsWith(TEXT("NewEnumerator")))
				{
					const TArray<FString> Units{TEXT("Episodes"),TEXT("Steps"),TEXT("Wins"),TEXT("Losses"),TEXT("Time")};
					const FString Ordinal=Token.Mid(13); const int32 N=FCString::Atoi(*Ordinal);
					if(Ordinal.IsEmpty() || !Ordinal.IsNumeric() || !Units.IsValidIndex(N)) { Error=TEXT("Invalid legacy stop-unit token: ")+Token; return false; }
					Token=Units[N];
				}
				int32 Index=Enum->GetIndexByNameString(Token);
				if(Index==INDEX_NONE) for(int32 I=0;I<Enum->NumEnums()-1;++I)
					if(Enum->GetDisplayNameTextByIndex(I).ToString()==Token) { Index=I; break; }
				if(Index==INDEX_NONE && Token.StartsWith(TEXT("NewEnumerator")))
				{
					const FString Ordinal=Token.Mid(13);
					if(!Ordinal.IsEmpty() && Ordinal.IsNumeric()) Index=FCString::Atoi(*Ordinal);
				}
				if(Index<0 || Index>=Enum->NumEnums()-1)
				{ Error=TEXT("Invalid CSV enum value for ")+Property->GetName()+TEXT(": ")+Token; return false; }
				Token=Cast<UUserDefinedEnum>(Enum) ? Enum->GetDisplayNameTextByIndex(Index).ToString() : Enum->GetNameStringByIndex(Index);
				if(Token.Contains(TEXT(" "))) Token=TEXT("\"")+Token+TEXT("\"");
			}
			Updated+=Text.Mid(End,Match.GetCaptureGroupBeginning(1)-End);
			Updated+=(IsArray ? TEXT("(") : TEXT(""))+FString::Join(Tokens,TEXT(","))+(IsArray ? TEXT(")") : TEXT(""));
			End=Match.GetCaptureGroupEnding(1);
		}
		if(End>0) Text=Updated+Text.Mid(End);
		return true;
	}
	bool ValidConfig(const JObject& C, FString& Error)
	{
		const auto Common=Object(C,TEXT("common")), Stop=Object(C,TEXT("stop")), Eval=Object(C,TEXT("evaluations"));
		const auto Env=Object(C,TEXT("discrete_env")), Dql=Object(C,TEXT("dql"));
		if(!Common || !Stop || !Eval || !Env || !Dql)
		{ Error=TEXT("Preset requires Common, Stop, Evaluations, Discrete_env and DQL configuration."); return false; }
		if(Key(String(Common,TEXT("algorithm")))!=TEXT("deepqlearning"))
		{ Error=TEXT("This Grid World campaign requires Deep Q-Learning presets."); return false; }
		if(!PositiveInteger(Number(Common,TEXT("max_steps_per_episode"))))
		{ Error=TEXT("Max steps per episode must be a positive integer."); return false; }
		if(!URLCampaignFunctionLibrary::HasAnyStopCondition(Number(Stop,TEXT("max_episodes")),Number(Stop,TEXT("max_total_steps")),
			Number(Stop,TEXT("max_win")),Number(Stop,TEXT("max_lose")),Number(Stop,TEXT("max_wall_clock_seconds"))))
		{ Error=TEXT("Campaign rows require at least one training stop condition."); return false; }
		if(!URLGridMapFunctionLibrary::ValidateGridMapConfiguration(Number(Env,TEXT("map_width")),Number(Env,TEXT("map_height")),
			Number(Env,TEXT("lava_count")),Number(Env,TEXT("wall_count")),Number(Env,TEXT("bonus_count")),Error)) return false;
		const double Radius=Number(Env,TEXT("view_radius"));
		const auto Layers=Array(Dql,TEXT("hidden_layers"));
		if(Radius<0 || Radius>1000 || Layers.Num()<2 || Layers[0]->AsNumber()!=(2*Radius+1)*(2*Radius+1)*4+2 || Layers.Last()->AsNumber()!=4)
		{ Error=TEXT("Network input/output sizes do not match the Grid World observation and four actions."); return false; }
		for(const auto& L:Layers) if(!PositiveInteger(L->AsNumber())) { Error=TEXT("Network layer sizes must be positive integers."); return false; }
		const auto Triggers=Array(Eval,TEXT("trigger_at")), TriggerUnits=Array(Eval,TEXT("trigger_unit"));
		const auto Amounts=Array(Eval,TEXT("test_amount")), Units=Array(Eval,TEXT("test_unit"));
		if(Triggers.Num()!=TriggerUnits.Num() || Triggers.Num()!=Amounts.Num() || Triggers.Num()!=Units.Num())
		{ Error=TEXT("Evaluation trigger, unit and duration arrays must have equal lengths."); return false; }
		for(int32 I=0;I<Triggers.Num();++I)
		{
			if(!PositiveInteger(Triggers[I]->AsNumber()) || !PositiveInteger(Amounts[I]->AsNumber()) || TriggerUnits[I]->AsString().IsEmpty() || Units[I]->AsString().IsEmpty())
			{ Error=TEXT("Evaluation checkpoints require positive trigger/duration values and explicit units."); return false; }
			for(int32 J=0;J<I;++J) if(TriggerUnits[J]->AsString()==TriggerUnits[I]->AsString() && Triggers[J]->AsNumber()>=Triggers[I]->AsNumber())
			{ Error=TEXT("Evaluation triggers using the same unit must increase in queue order."); return false; }
		}
		if(Boolean(Eval,TEXT("eval_after_max_episode")) && (!PositiveInteger(Number(Eval,TEXT("last_eval_amount"))) || String(Eval,TEXT("last_eval_unit")).IsEmpty()))
		{ Error=TEXT("Final evaluation requires a positive duration and an explicit unit."); return false; }
		return true;
	}
	bool Preset(const JObject& P, FString& Error)
	{
		if(!P || String(P,TEXT("preset_name")).IsEmpty()) { Error=TEXT("Preset name is missing."); return false; }
		const double Count=Number(P,TEXT("repeat_count"),1), Start=Number(P,TEXT("seed_start")), Step=Number(P,TEXT("seed_step"),1);
		if(!PositiveInteger(Count) || !FMath::IsFinite(Start) || !FMath::IsFinite(Step) || Start<0 || Step<0 || Start+Step*(Count-1)>MAX_int32)
		{ Error=TEXT("Repeat count and seed range are invalid or overflow int32."); return false; }
		return ValidConfig(Object(P,TEXT("config")),Error);
	}
	bool AddJsonRow(UDataTable* Table, FName Name, const JObject& P, FString& Error)
	{
		if(!Preset(P,Error)) return false;
		UScriptStruct* S=const_cast<UScriptStruct*>(Table->GetRowStruct());
		uint8* Data=static_cast<uint8*>(FMemory::Malloc(S->GetStructureSize(),S->GetMinAlignment())); S->InitializeStruct(Data);
		const bool Ok=URLPresetFunctionLibrary::JsonToStructNative(Json(P),S,Data);
		if(Ok) Table->AddRow(Name,Data,S);
		S->DestroyStruct(Data); FMemory::Free(Data);
		if(!Ok) Error=TEXT("Preset JSON does not match the current campaign row schema.");
		return Ok;
	}
	UDataTable* EmptyTable(const UDataTable* Schema, FString& Error)
	{
		if(!Schema || !Schema->GetRowStruct()) { Error=TEXT("Campaign row schema table is missing."); return nullptr; }
		UDataTable* T=NewObject<UDataTable>(GetTransientPackage()); T->RowStruct=const_cast<UScriptStruct*>(Schema->GetRowStruct()); return T;
	}
	bool ValidateTable(UDataTable* Table, const TArray<FName>& Ordered, TArray<FName>& Names, TArray<int32>& Counts, FString& Error)
	{
		Names.Reset(); Counts.Reset(); TSet<FName> Seen; int64 Total=0;
		for(FName N:Ordered)
		{
			if(N.IsNone() || Seen.Contains(N)) { Error=TEXT("Duplicate or empty campaign row name."); return false; } Seen.Add(N);
			auto P=RowJson(Table,N); if(!P) { Error=TEXT("Campaign row could not be read: ")+N.ToString(); return false; }
			if(!Boolean(P,TEXT("enabled"),true)) continue;
			if(!Preset(P,Error)) { Error=N.ToString()+TEXT(": ")+Error; return false; }
			const int32 Count=Number(P,TEXT("repeat_count"),1); Total+=Count;
			if(Total>MAX_int32) { Error=TEXT("Total campaign run count overflows int32."); return false; }
			Names.Add(N); Counts.Add(Count);
		}
		if(Names.IsEmpty()) { Error=TEXT("Campaign contains no enabled, valid rows."); return false; }
		return true;
	}
	FString Payload(const UDataTable* Table, const TArray<FName>& Names)
	{
		FString Text;
		for(FName N:Names) Text+=N.ToString()+TEXT("\n")+Json(RowJson(Table,N))+TEXT("\n");
		return Text;
	}
	FString Definition(const UDataTable* Table, const TArray<FName>& Names)
	{
		auto O=MakeShared<FJsonObject>(); O->SetNumberField(TEXT("schemaVersion"),1); O->SetStringField(TEXT("rowStruct"),Table->GetRowStruct()->GetPathName());
		TArray<TSharedPtr<FJsonValue>> Rows;
		for(FName N:Names) { auto R=MakeShared<FJsonObject>(); R->SetStringField(TEXT("name"),N.ToString()); R->SetObjectField(TEXT("preset"),RowJson(Table,N)); Rows.Add(MakeShared<FJsonValueObject>(R)); }
		O->SetArrayField(TEXT("rows"),Rows); O->SetStringField(TEXT("fingerprint"),Hash(Payload(Table,Names))); return Json(O);
	}
	bool ReadDefinition(const FString& Text, const UDataTable* Schema, UDataTable*& Table, TArray<FName>& Names, TArray<int32>& Counts, FString& Error)
	{
		auto O=Parse(Text); if(!O || Number(O,TEXT("schemaVersion"))!=1 || !Schema || String(O,TEXT("rowStruct"))!=Schema->GetRowStruct()->GetPathName())
		{ Error=TEXT("Unsupported campaign definition version or row schema."); return false; }
		UDataTable* T=EmptyTable(Schema,Error); if(!T) return false;
		TArray<FName> Ordered; TSet<FName> Unique;
		for(const auto& V:Array(O,TEXT("rows")))
		{
			if(V->Type!=EJson::Object) { Error=TEXT("Invalid campaign definition row."); return false; }
			auto R=V->AsObject(); FName N(*String(R,TEXT("name")));
			if(N.IsNone() || Unique.Contains(N)) { Error=TEXT("Duplicate or empty campaign row name."); return false; } Unique.Add(N);
			if(!AddJsonRow(T,N,Object(R,TEXT("preset")),Error)) return false; Ordered.Add(N);
		}
		if(!ValidateTable(T,Ordered,Names,Counts,Error)) return false;
		if(String(O,TEXT("fingerprint"))!=Hash(Payload(T,Names))) { Error=TEXT("Campaign snapshot fingerprint mismatch."); return false; }
		Table=T; return true;
	}
	FString RateKey(const JObject& C)
	{
		return Hash(Json(Object(C,TEXT("dql")))+Json(Object(C,TEXT("discrete_env"))));
	}
	FString RatePath(const JObject& C) { return FPaths::ProjectSavedDir()/TEXT("Performance")/(TEXT("GridRate_")+RateKey(C)+TEXT(".json")); }
	FRLDurationEstimate Estimate(const JObject& C, bool HardMaps, int32 MapCount)
	{
		FRLDurationEstimate E; E.Label=TEXT("Duration: unavailable"); if(!C) return E;
		auto Common=Object(C,TEXT("common")), Stop=Object(C,TEXT("stop")), Eval=Object(C,TEXT("evaluations"));
		const double Limit=Number(Common,TEXT("max_steps_per_episode")); if(Limit<=0) return E;
		double Rate=DefaultRate; FString Text;
		if(FFileHelper::LoadFileToString(Text,*RatePath(C)))
		{ auto Sample=Parse(Text); const double R=Number(Sample,TEXT("stepsPerSecond")); if(FMath::IsFinite(R) && R>0) { Rate=R; E.Calibrated=true; } }
		double Training=MAX_dbl;
		if(Number(Stop,TEXT("max_total_steps"))>0) Training=FMath::Min(Training,Number(Stop,TEXT("max_total_steps")));
		if(Number(Stop,TEXT("max_episodes"))>0) Training=FMath::Min(Training,Number(Stop,TEXT("max_episodes"))*Limit);
		if(Number(Stop,TEXT("max_wall_clock_seconds"))>0) Training=FMath::Min(Training,Number(Stop,TEXT("max_wall_clock_seconds"))*Rate);
		if(Training==MAX_dbl) { E.Label=TEXT("Duration: unknown (outcome-based or unlimited stop)"); return E; }
		auto Budget=[Limit,Rate](double Amount,const FString& Unit)->double
		{
			const FString U=Key(Unit);
			if(U.Contains(TEXT("step"))) return Amount;
			if(U.Contains(TEXT("episode"))) return Amount*Limit;
			if(U.Contains(TEXT("time")) || U.Contains(TEXT("clock")) || U.Contains(TEXT("second"))) return Amount*Rate;
			return -1;
		};
		double Tests=0; int32 Phases=0; const auto Amounts=Array(Eval,TEXT("test_amount")), Units=Array(Eval,TEXT("test_unit"));
		if(Amounts.Num()!=Units.Num()) return E;
		for(int32 I=0;I<Amounts.Num();++I) { double B=Budget(Amounts[I]->AsNumber(),Units[I]->AsString()); if(B<0) { E.Label=TEXT("Duration: unknown (outcome-based evaluation)"); return E; } Tests+=B; ++Phases; }
		if(Boolean(Eval,TEXT("eval_after_max_episode"))) { double B=Budget(Number(Eval,TEXT("last_eval_amount")),String(Eval,TEXT("last_eval_unit"))); if(B<0) return E; Tests+=B; ++Phases; }
		if(HardMaps && Phases>0 && MapCount<=0) { E.Label=TEXT("Duration: unavailable (hard-map table is invalid or empty)"); return E; }
		E.BudgetSteps=Training+Tests+(HardMaps ? Phases*static_cast<double>(FMath::Max(0,MapCount))*Limit : 0);
		E.Seconds=E.BudgetSteps/Rate; E.Bounded=FMath::IsFinite(E.Seconds);
		const int64 Minutes=FMath::CeilToDouble(E.Seconds/60.0);
		const FString Duration=Minutes<60 ? FString::Printf(TEXT("%lld min"),FMath::Max<int64>(1,Minutes)) : FString::Printf(TEXT("%lld h %02lld min"),Minutes/60,Minutes%60);
		E.Label=TEXT("Estimated budget: ")+Duration+(E.Calibrated ? TEXT(" (measured rate; episodes may end earlier)") : TEXT(" (30 steps/s assumed; episodes may end earlier)"));
		return E;
	}
}

bool URLCampaignDefinitionFunctionLibrary::ValidatePresetJson(const FString& Text, FString& Error)
{
	Error.Reset(); return Preset(Parse(Text),Error);
}

bool URLCampaignDefinitionFunctionLibrary::ParseCampaignQueueEntry(const FString& File, const FString& Repeats,
	const FString& Start, const FString& Step, FRLCampaignQueueEntry& Entry, FString& Error)
{
	Entry=FRLCampaignQueueEntry(); Entry.PresetFile=File; Entry.RepeatCount=0; Error.Reset();
	auto ParseInt=[](const FString& Input,int32& Out)->bool
	{
		const FString S=Input.TrimStartAndEnd(); if(S.IsEmpty()) return false; int64 N=0;
		for(TCHAR C:S) { if(C<'0' || C>'9') return false; N=N*10+C-'0'; if(N>MAX_int32) return false; }
		Out=static_cast<int32>(N); return true;
	};
	int32 Count,First,Stride;
	if(!ParseInt(Repeats,Count) || Count<1 || !ParseInt(Start,First) || !ParseInt(Step,Stride)
		|| static_cast<int64>(First)+static_cast<int64>(Stride)*(Count-1)>MAX_int32)
	{ Error=TEXT("Enter a positive repeat count and nonnegative integer seeds within int32 range."); return false; }
	Entry.RepeatCount=Count; Entry.SeedStart=First; Entry.SeedStep=Stride; return true;
}

TArray<FString> URLCampaignDefinitionFunctionLibrary::ListCampaignSources()
{
	TArray<FString> Out{TEXT("Built-in DataTable")};
	for(const FString& S:URLPresetFunctionLibrary::ListFiles(ERLFileRoot::Project,TEXT("CampaignPresets"),TEXT("csv"),false)) Out.Add(TEXT("CSV/")+S);
	for(const FString& S:URLPresetFunctionLibrary::ListFiles(ERLFileRoot::Saved,TEXT("CampaignDefinitions"),TEXT("json"),false)) Out.Add(TEXT("Saved/")+S);
	return Out;
}

bool URLCampaignDefinitionFunctionLibrary::BuildPresetCampaign(const TArray<FRLCampaignQueueEntry>& Entries, const UDataTable* Schema,
	UDataTable*& Table, TArray<FName>& Names, TArray<int32>& Counts, FString& Error)
{
	Table=nullptr; Names.Reset(); Counts.Reset(); Error.Reset(); UDataTable* T=EmptyTable(Schema,Error); if(!T) return false;
	TArray<FName> Ordered;
	for(int32 I=0;I<Entries.Num();++I)
	{
		const auto& E=Entries[I];
		// A new queue row has no preset yet; refuse it before any file access instead of reading "Presets/.json".
		if(E.PresetFile.TrimStartAndEnd().IsEmpty()) { Error=TEXT("Select a saved preset."); return false; }
		FString File=E.PresetFile; if(!File.EndsWith(TEXT(".json"))) File+=TEXT(".json");
		if(!SafeName(File)) { Error=TEXT("Select a valid saved preset filename."); return false; }
		FString Text; if(!URLPresetFunctionLibrary::LoadTextFile(ERLFileRoot::Saved,TEXT("Presets/")+File,Text)) { Error=TEXT("Could not read preset: ")+File; return false; }
		auto P=Parse(Text); if(!P) { Error=TEXT("Malformed preset JSON: ")+File; return false; }
		P->SetNumberField(Field(P,TEXT("repeat_count")),E.RepeatCount); P->SetNumberField(Field(P,TEXT("seed_start")),E.SeedStart);
		P->SetNumberField(Field(P,TEXT("seed_step")),E.SeedStep); P->SetBoolField(Field(P,TEXT("enabled")),true);
		auto Eval=Object(Object(P,TEXT("config")),TEXT("evaluations")); if(Eval) Eval->SetNumberField(Field(Eval,TEXT("current_index")),0);
		FName N(*FString::Printf(TEXT("Entry_%06d"),I+1)); if(!AddJsonRow(T,N,P,Error)) { Error=File+TEXT(": ")+Error; return false; } Ordered.Add(N);
	}
	if(!ValidateTable(T,Ordered,Names,Counts,Error)) return false; Table=T; return true;
}

bool URLCampaignDefinitionFunctionLibrary::LoadCampaignSource(const FString& Source, const UDataTable* Schema,
	UDataTable*& Table, TArray<FName>& Names, TArray<int32>& Counts, FString& Error)
{
	Table=nullptr; Names.Reset(); Counts.Reset(); Error.Reset(); UDataTable* T=EmptyTable(Schema,Error); if(!T) return false;
	if(Source==TEXT("Built-in DataTable"))
	{
		auto Ordered=Schema->GetRowNames(); Ordered.Sort(FNameLexicalLess());
		for(FName N:Ordered) { auto P=RowJson(Schema,N); if(P && !Boolean(P,TEXT("enabled"),true)) continue; if(!AddJsonRow(T,N,P,Error)) return false; }
		Ordered=T->GetRowNames(); Ordered.Sort(FNameLexicalLess());
		if(!ValidateTable(T,Ordered,Names,Counts,Error)) return false; Table=T; return true;
	}
	const bool Csv=Source.StartsWith(TEXT("CSV/")), Saved=Source.StartsWith(TEXT("Saved/"));
	const FString File=Source.Mid(Csv ? 4 : 6);
	if((!Csv && !Saved) || !SafeName(File) || !(Csv ? File.EndsWith(TEXT(".csv")) : File.EndsWith(TEXT(".json"))))
	{ Error=TEXT("Select a listed campaign source."); return false; }
	FString Text;
	if(!URLPresetFunctionLibrary::LoadTextFile(Csv ? ERLFileRoot::Project : ERLFileRoot::Saved,(Csv ? TEXT("CampaignPresets/") : TEXT("CampaignDefinitions/"))+File,Text))
	{ Error=TEXT("Campaign source could not be read: ")+Source; return false; }
	if(Saved) return ReadDefinition(Text,Schema,Table,Names,Counts,Error);
	FCsvParser Parser(Text); const auto& Rows=Parser.GetRows(); if(Rows.Num()<2 || Rows[0].IsEmpty()) { Error=TEXT("Campaign CSV is empty."); return false; }
	TArray<FName> Ordered; TSet<FName> Seen;
	for(int32 I=1;I<Rows.Num();++I)
	{
		if(Rows[I].Num()!=Rows[0].Num()) { Error=FString::Printf(TEXT("CSV row %d has an invalid column count."),I+1); return false; }
		FName N(Rows[I][0]); if(N.IsNone() || Seen.Contains(N)) { Error=TEXT("Campaign CSV has duplicate or empty row names."); return false; } Seen.Add(N); Ordered.Add(N);
	}
	FString Normalized;
	for(int32 I=0;I<Rows.Num();++I)
	{
		TArray<FString> Cells;
		for(const TCHAR* Raw:Rows[I])
		{
			FString Cell(Raw);
			if(I>0) for(TFieldIterator<FProperty> It(T->GetRowStruct());It;++It) if(!NormalizeEnums(*It,Cell,Error)) return false;
			Cells.Add(TEXT("\"")+Cell.Replace(TEXT("\""),TEXT("\"\""))+TEXT("\""));
		}
		Normalized+=FString::Join(Cells,TEXT(","))+TEXT("\n");
	}
	const auto Problems=T->CreateTableFromCSVString(Normalized); if(!Problems.IsEmpty()) { Error=FString::Join(Problems,TEXT("\n")); return false; }
	if(!ValidateTable(T,Ordered,Names,Counts,Error)) return false; Table=T; return true;
}

bool URLCampaignDefinitionFunctionLibrary::SaveCampaignDefinition(const UDataTable* Table, const TArray<FName>& Names,
	const FString& Label, FString& Source, FString& Error)
{
	Source.Reset(); Error.Reset(); if(!Table || Names.IsEmpty()) { Error=TEXT("Build a valid campaign before saving."); return false; }
	const FString File=URLPresetFunctionLibrary::MakeSafeFileStem(Label,TEXT("Campaign"))+TEXT("_")+FGuid::NewGuid().ToString(EGuidFormats::Digits)+TEXT(".json");
	if(!WriteNew(FPaths::ProjectSavedDir()/TEXT("CampaignDefinitions")/File,Definition(Table,Names),Error)) return false;
	Source=TEXT("Saved/")+File; return true;
}

bool URLCampaignDefinitionFunctionLibrary::StartCampaignSession(const UDataTable* Table, const TArray<FName>& Names,
	const FString& Label, FString& Id, FString& Error)
{
	Id.Reset(); Error.Reset(); if(!Table || Names.IsEmpty()) { Error=TEXT("Build or load a valid campaign first."); return false; }
	const FString Candidate=URLCampaignFunctionLibrary::MakeCampaignId(Label,false).Left(47)+TEXT("_")+FGuid::NewGuid().ToString(EGuidFormats::Digits);
	const FString Snapshot=Definition(Table,Names);
	if(!WriteNew(SessionPath(Candidate),Snapshot,Error)) return false;
	if(!URLCampaignFunctionLibrary::BeginCampaignProgress(Candidate,TEXT("snapshot:")+Hash(Snapshot))) { Error=TEXT("Could not create campaign progress journal."); return false; }
	Id=Candidate; return true;
}

FString URLCampaignDefinitionFunctionLibrary::MakeCampaignRunIdentity(const FString& CampaignId, FName RowName, int32 RepeatIndex, int32 Seed)
{
	// Preserve readable row/repeat identity and a fresh attempt GUID within the log helper's 80-character limit.
	return URLPresetFunctionLibrary::MakeSafeFileStem(RowName.ToString(),TEXT("Run")).Left(14)
		+FString::Printf(TEXT("_r%d_s%d_"),FMath::Max(0,RepeatIndex),FMath::Max(0,Seed))
		+Hash(CampaignId).Left(8)+TEXT("_")+FGuid::NewGuid().ToString(EGuidFormats::Digits);
}

bool URLCampaignDefinitionFunctionLibrary::ResumeCampaignSession(const FString& Id, const FString& OriginalSource, const UDataTable* Schema,
	UDataTable*& Table, TArray<FName>& Names, TArray<int32>& Counts, TArray<FRLCampaignProgressEntry>& Progress, int32& Remaining, FString& Error)
{
	Table=nullptr; Names.Reset(); Counts.Reset(); Progress.Reset(); Remaining=0; Error.Reset();
	if(!SafeName(Id)) { Error=TEXT("Invalid campaign identity."); return false; }
	FString Source; int32 Discarded=0;
	if(!URLCampaignFunctionLibrary::ReadCampaignProgress(Id,Progress,Source,Discarded)) { Error=TEXT("Progress journal could not be read."); return false; }
	if(Discarded>0) { Error=TEXT("Journal contains incomplete/corrupt records; preserve it and inspect before resuming."); return false; }
	FString Text; const bool Snapshot=FFileHelper::LoadFileToString(Text,*SessionPath(Id));
	if(Snapshot)
	{
		if(Source.StartsWith(TEXT("snapshot:")) && Source!=TEXT("snapshot:")+Hash(Text)) { Error=TEXT("Session snapshot differs from the journal fingerprint."); return false; }
		if(!ReadDefinition(Text,Schema,Table,Names,Counts,Error)) return false;
	}
	else
	{
		if(!OriginalSource.StartsWith(TEXT("CSV/"))) { Error=TEXT("Legacy campaign: select its original CSV source before resuming. Completed runs will be retained."); return false; }
		if(!LoadCampaignSource(OriginalSource,Schema,Table,Names,Counts,Error)) return false;
	}
	TSet<FString> Completed;
	for(const auto& E:Progress)
	{
		const int32 Index=Names.Find(E.RowName); const FString Pair=E.RowName.ToString()+TEXT(":")+FString::FromInt(E.RepeatIndex);
		if(Index==INDEX_NONE || E.RepeatIndex<0 || E.RepeatIndex>=Counts[Index] || Completed.Contains(Pair)) { Error=TEXT("Journal rows/repeats do not match this campaign definition."); Table=nullptr; return false; }
		auto P=RowJson(Table,E.RowName);
		if(E.Seed!=URLCampaignFunctionLibrary::DeriveCampaignSeed(Number(P,TEXT("seed_start")),Number(P,TEXT("seed_step")),E.RepeatIndex))
		{ Error=TEXT("Journal seed differs from the selected source; use the original campaign CSV."); Table=nullptr; return false; }
		Completed.Add(Pair);
	}
	int32 Row,Repeat;
	if(!URLCampaignFunctionLibrary::ComputeCampaignResumePoint(Names,Counts,Progress,Row,Repeat,Remaining)) { Error=TEXT("This campaign has no remaining runs."); Table=nullptr; return false; }
	if(!Snapshot && !WriteNew(SessionPath(Id),Definition(Table,Names),Error)) { Table=nullptr; return false; }
	return true;
}

FRLDurationEstimate URLCampaignDefinitionFunctionLibrary::EstimateExperimentDuration(const FString& Text, bool HardMaps, int32 Count)
{
	return Estimate(Parse(Text),HardMaps,Count);
}

FRLDurationEstimate URLCampaignDefinitionFunctionLibrary::EstimateCampaignDuration(const UDataTable* Table, const TArray<FName>& Names, bool HardMaps, int32 Count)
{
	FRLDurationEstimate Result; Result.Label=TEXT("Campaign duration: add or load presets"); if(!Table || Names.IsEmpty()) return Result;
	Result.Bounded=true; Result.Calibrated=true;
	for(FName N:Names)
	{
		auto P=RowJson(Table,N); auto E=Estimate(Object(P,TEXT("config")),HardMaps,Count);
		if(!E.Bounded) { Result.Bounded=false; Result.Label=TEXT("Campaign duration: unknown (unbounded row)"); return Result; }
		const double Repeats=Number(P,TEXT("repeat_count"),1); Result.Seconds+=E.Seconds*Repeats; Result.BudgetSteps+=E.BudgetSteps*Repeats; Result.Calibrated&=E.Calibrated;
	}
	const int64 Minutes=FMath::CeilToDouble(Result.Seconds/60);
	Result.Label=FString::Printf(TEXT("Campaign budget: %lld h %02lld min (%s; early terminals may shorten it)"),Minutes/60,Minutes%60,
		Result.Calibrated ? TEXT("measured rates") : TEXT("includes assumed 30 steps/s rates")); return Result;
}

bool URLCampaignDefinitionFunctionLibrary::RecordDurationSample(const FString& Text, int32 Steps, double Seconds)
{
	auto C=Parse(Text); if(!C || Steps<30 || !FMath::IsFinite(Seconds) || Seconds<0.5) return false;
	auto O=MakeShared<FJsonObject>(); O->SetNumberField(TEXT("stepsPerSecond"),Steps/Seconds); O->SetNumberField(TEXT("sampleSteps"),Steps); O->SetNumberField(TEXT("elapsedSeconds"),Seconds);
	O->SetStringField(TEXT("recordedAt"),URLCampaignFunctionLibrary::NowTimestamp());
	const FString Path=RatePath(C); IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true);
	const FString Temp=Path+TEXT(".")+FGuid::NewGuid().ToString(EGuidFormats::Digits)+TEXT(".tmp"); FString Error;
	if(!WriteNew(Temp,Json(O),Error)) return false;
	return IFileManager::Get().Move(*Path,*Temp,true,true);
}
