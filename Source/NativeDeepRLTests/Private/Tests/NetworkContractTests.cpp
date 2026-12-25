// Copyright (c) 2026 Génialmanos. See LICENSE.txt.

// Tests of the network contract (extension contract 3): UNeuralNetwork through the interfaces,
// and a second, test-only implementation exercised by the same generic helper.

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Contracts/RLNetworkModel.h"
#include "IO/RLPathPolicy.h"
#include "UNeuralNetwork.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/BufferArchive.h"
#include "Serialization/MemoryReader.h"

namespace RLNetworkContractTestHelpers
{
	const TCHAR* const Folder = TEXT("Tests/NetworkContract");

	void DeleteFolder()
	{
		IFileManager::Get().DeleteDirectory(
			*FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Models") / Folder), false, true);
	}

	bool SameBits(const TArray<float>& A, const TArray<float>& B)
	{
		return A.Num() == B.Num() && (A.Num() == 0 || FMemory::Memcmp(A.GetData(), B.GetData(), A.Num() * sizeof(float)) == 0);
	}

	/**
	 * Second implementation used as a fixture: one linear layer y = W x + b trained by plain SGD.
	 * It shares no code with UNeuralNetwork, which is the point.
	 */
	class FRLTestLinearNetwork : public IRLNetworkTraining, public IRLNetworkParameters
	{
	public:
		FRLTestLinearNetwork(int32 InInputs, int32 InOutputs, int32 Seed)
			: Inputs(InInputs)
			, Outputs(InOutputs)
		{
			FRandomStream Stream(Seed);
			Weights.SetNumUninitialized(Inputs * Outputs);
			for (float& Weight : Weights)
			{
				Weight = Stream.FRandRange(-0.5f, 0.5f);
			}
			Biases.Init(0.0f, Outputs);
		}

		virtual ERLNetworkKind GetKind() const override { return ERLNetworkKind::Dense; }
		virtual int32 GetInputSize() const override { return Inputs; }
		virtual int32 GetOutputSize() const override { return Outputs; }
		virtual bool IsStateful() const override { return false; }
		virtual TSharedPtr<IRLNetworkContext> CreateContext() const override { return nullptr; }

		virtual bool PredictWithContext(IRLNetworkContext* Context, const TArray<float>& In, TArray<float>& Out) override
		{
			Out.Reset();
			if (In.Num() != Inputs)
			{
				return false;
			}
			Out.SetNumUninitialized(Outputs);
			for (int32 Row = 0; Row < Outputs; ++Row)
			{
				float Sum = Biases[Row];
				for (int32 Column = 0; Column < Inputs; ++Column)
				{
					Sum += Weights[Row * Inputs + Column] * In[Column];
				}
				Out[Row] = Sum;
			}
			return true;
		}

		virtual TArray<float> TrainOnQBatch(const TArray<TArray<float>>& States, const TArray<int32>& Actions,
			const TArray<float>& TargetQValues, const TArray<float>& SampleWeights, float LearningRate) override
		{
			TArray<TArray<float>> OutputGradients;
			TArray<float> Errors;
			for (int32 Sample = 0; Sample < States.Num(); ++Sample)
			{
				TArray<float> Prediction;
				PredictWithContext(nullptr, States[Sample], Prediction);
				TArray<float>& Gradient = OutputGradients.AddZeroed_GetRef();
				Gradient.Init(0.0f, Outputs);
				const float Error = TargetQValues[Sample] - Prediction[Actions[Sample]];
				Gradient[Actions[Sample]] = Error * (SampleWeights.IsEmpty() ? 1.0f : SampleWeights[Sample]);
				Errors.Add(Error);
			}
			TrainWithOutputGradientBatch(States, OutputGradients, LearningRate);
			return Errors;
		}

		virtual TArray<float> TrainRegressionBatch(const TArray<TArray<float>>& InInputs,
			const TArray<TArray<float>>& Targets, const TArray<float>& SampleWeights, float LearningRate) override
		{
			TArray<TArray<float>> OutputGradients;
			TArray<float> Errors;
			for (int32 Sample = 0; Sample < InInputs.Num(); ++Sample)
			{
				TArray<float> Prediction;
				PredictWithContext(nullptr, InInputs[Sample], Prediction);
				TArray<float>& Gradient = OutputGradients.AddZeroed_GetRef();
				Gradient.SetNumUninitialized(Outputs);
				for (int32 Row = 0; Row < Outputs; ++Row)
				{
					Gradient[Row] = (Targets[Sample][Row] - Prediction[Row]) * (SampleWeights.IsEmpty() ? 1.0f : SampleWeights[Sample]);
				}
				Errors.Add(Outputs == 1 ? Gradient[0] : 0.0f);
			}
			TrainWithOutputGradientBatch(InInputs, OutputGradients, LearningRate);
			return Errors;
		}

		virtual TArray<float> ComputeInputGradient(const TArray<float>& Input, const TArray<float>& OutputGradient) override
		{
			TArray<float> Gradient;
			Gradient.Init(0.0f, Inputs);
			for (int32 Row = 0; Row < Outputs; ++Row)
			{
				for (int32 Column = 0; Column < Inputs; ++Column)
				{
					Gradient[Column] += Weights[Row * Inputs + Column] * OutputGradient[Row];
				}
			}
			return Gradient;
		}

		virtual void TrainWithOutputGradientBatch(const TArray<TArray<float>>& InInputs,
			const TArray<TArray<float>>& OutputGradients, float LearningRate) override
		{
			const float Scale = LearningRate / static_cast<float>(FMath::Max(1, InInputs.Num()));
			for (int32 Sample = 0; Sample < InInputs.Num(); ++Sample)
			{
				for (int32 Row = 0; Row < Outputs; ++Row)
				{
					for (int32 Column = 0; Column < Inputs; ++Column)
					{
						Weights[Row * Inputs + Column] += Scale * OutputGradients[Sample][Row] * InInputs[Sample][Column];
					}
					Biases[Row] += Scale * OutputGradients[Sample][Row];
				}
			}
		}

		virtual FName GetImplementationName() const override
		{
			static const FName Name(TEXT("TestLinear"));
			return Name;
		}

		virtual bool CopyParametersFrom(const IRLNetworkParameters& Source) override
		{
			if (Source.GetImplementationName() != GetImplementationName())
			{
				return false;
			}
			const FRLTestLinearNetwork& Other = static_cast<const FRLTestLinearNetwork&>(Source);
			if (Other.Inputs != Inputs || Other.Outputs != Outputs)
			{
				return false;
			}
			Weights = Other.Weights;
			Biases = Other.Biases;
			return true;
		}

		virtual bool SoftCopyParametersFrom(const IRLNetworkParameters& Source, float Tau) override
		{
			if (Source.GetImplementationName() != GetImplementationName() || !(Tau > 0.0f && Tau < 1.0f))
			{
				return false;
			}
			const FRLTestLinearNetwork& Other = static_cast<const FRLTestLinearNetwork&>(Source);
			if (Other.Inputs != Inputs || Other.Outputs != Outputs)
			{
				return false;
			}
			for (int32 Index = 0; Index < Weights.Num(); ++Index)
			{
				Weights[Index] = Tau * Other.Weights[Index] + (1.0f - Tau) * Weights[Index];
			}
			for (int32 Index = 0; Index < Biases.Num(); ++Index)
			{
				Biases[Index] = Tau * Other.Biases[Index] + (1.0f - Tau) * Biases[Index];
			}
			return true;
		}

		virtual bool SaveCheckpoint(const FString& RelativePath, FString& OutError) override
		{
			FString FullPath;
			if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, RelativePath, FullPath, OutError))
			{
				return false;
			}
			FBufferArchive Archive;
			int32 SavedInputs = Inputs;
			int32 SavedOutputs = Outputs;
			Archive << SavedInputs << SavedOutputs << Weights << Biases;
			IFileManager::Get().MakeDirectory(*FPaths::GetPath(FullPath), true);
			return FFileHelper::SaveArrayToFile(Archive, *FullPath);
		}

		virtual bool LoadCheckpoint(const FString& RelativePath, FString& OutError) override
		{
			FString FullPath;
			TArray<uint8> Bytes;
			if (!RLPathPolicy::ResolveUnderRoot(RLPathPolicy::ERoot::SavedModels, RelativePath, FullPath, OutError)
				|| !FFileHelper::LoadFileToArray(Bytes, *FullPath))
			{
				return false;
			}
			FMemoryReader Reader(Bytes);
			int32 LoadedInputs = 0;
			int32 LoadedOutputs = 0;
			TArray<float> LoadedWeights;
			TArray<float> LoadedBiases;
			Reader << LoadedInputs << LoadedOutputs << LoadedWeights << LoadedBiases;
			if (Reader.IsError() || LoadedInputs != Inputs || LoadedOutputs != Outputs
				|| LoadedWeights.Num() != Inputs * Outputs || LoadedBiases.Num() != Outputs)
			{
				OutError = TEXT("layout mismatch");
				return false;
			}
			Weights = MoveTemp(LoadedWeights);
			Biases = MoveTemp(LoadedBiases);
			return true;
		}

	private:
		int32 Inputs = 0;
		int32 Outputs = 0;
		TArray<float> Weights;
		TArray<float> Biases;
	};

	/**
	 * Generic checks written only against the interfaces. Net and Other must be distinct, stateless,
	 * linear-output implementations of the same kind with 2 inputs and 1 output, and Other must hold
	 * different parameters.
	 */
	void RunGenericContractChecks(FAutomationTestBase& Test, const FString& Label, IRLNetworkTraining& Net,
		IRLNetworkParameters& NetParameters, IRLNetworkInference& Other, IRLNetworkParameters& OtherParameters)
	{
		const TArray<float> Probe = { 0.3f, -0.7f };
		Test.TestEqual(Label + TEXT(": input size"), Net.GetInputSize(), 2);
		Test.TestEqual(Label + TEXT(": output size"), Net.GetOutputSize(), 1);
		Test.TestFalse(Label + TEXT(": a dense network is stateless"), Net.IsStateful());
		Test.TestFalse(Label + TEXT(": a stateless network has no context"), Net.CreateContext().IsValid());
		Test.TestTrue(Label + TEXT(": the kind is Dense"), Net.GetKind() == ERLNetworkKind::Dense);

		TArray<float> Output;
		Test.TestTrue(Label + TEXT(": predicts through the interface"), Net.PredictWithContext(nullptr, Probe, Output) && Output.Num() == 1);
		TArray<float> Rejected;
		Test.TestFalse(Label + TEXT(": refuses a wrong input size"), Net.PredictWithContext(nullptr, { 1.0f }, Rejected));

		// Regression toward y = 0.5 x0 - 0.25 x1 lowers the error.
		const TArray<TArray<float>> Inputs = { { 1.0f, 0.0f }, { 0.0f, 1.0f }, { 1.0f, 1.0f }, { -1.0f, 0.5f } };
		TArray<TArray<float>> Targets;
		for (const TArray<float>& Input : Inputs)
		{
			Targets.Add({ 0.5f * Input[0] - 0.25f * Input[1] });
		}
		const auto MeanSquaredError = [&Net, &Inputs, &Targets]()
		{
			float Sum = 0.0f;
			for (int32 Index = 0; Index < Inputs.Num(); ++Index)
			{
				TArray<float> Prediction;
				Net.PredictWithContext(nullptr, Inputs[Index], Prediction);
				Sum += FMath::Square(Prediction[0] - Targets[Index][0]);
			}
			return Sum / Inputs.Num();
		};
		const float ErrorBefore = MeanSquaredError();
		for (int32 Epoch = 0; Epoch < 200; ++Epoch)
		{
			Net.TrainRegressionBatch(Inputs, Targets, {}, 0.05f);
		}
		Test.TestTrue(Label + TEXT(": regression lowers the error"), MeanSquaredError() < ErrorBefore * 0.5f);

		const TArray<float> InputGradient = Net.ComputeInputGradient(Probe, { 1.0f });
		Test.TestEqual(Label + TEXT(": input gradient has one value per input"), InputGradient.Num(), 2);

		// Parameters: a copy makes the outputs equal, a soft copy lands between both networks.
		TArray<float> OtherOutput;
		Other.PredictWithContext(nullptr, Probe, OtherOutput);
		TArray<float> Before;
		Net.PredictWithContext(nullptr, Probe, Before);
		Test.TestTrue(Label + TEXT(": a soft copy is accepted"), NetParameters.SoftCopyParametersFrom(OtherParameters, 0.5f));
		TArray<float> Between;
		Net.PredictWithContext(nullptr, Probe, Between);
		Test.TestEqual(Label + TEXT(": a linear soft copy lands halfway"), Between[0], 0.5f * (Before[0] + OtherOutput[0]), 1.e-5f);
		Test.TestFalse(Label + TEXT(": Tau outside (0, 1) is refused"), NetParameters.SoftCopyParametersFrom(OtherParameters, 1.0f));
		Test.TestTrue(Label + TEXT(": a hard copy is accepted"), NetParameters.CopyParametersFrom(OtherParameters));
		TArray<float> Copied;
		Net.PredictWithContext(nullptr, Probe, Copied);
		Test.TestTrue(Label + TEXT(": a hard copy reproduces the source"), SameBits(Copied, OtherOutput));

		// Checkpoints round-trip, and a refused path changes nothing.
		FString Error;
		const FString Path = FString(Folder) / (Label + TEXT(".ckpt"));
		Test.TestTrue(Label + TEXT(": checkpoint saves"), NetParameters.SaveCheckpoint(Path, Error));
		Net.TrainRegressionBatch(Inputs, Targets, {}, 0.05f);
		Test.TestTrue(Label + TEXT(": checkpoint loads"), NetParameters.LoadCheckpoint(Path, Error));
		TArray<float> Reloaded;
		Net.PredictWithContext(nullptr, Probe, Reloaded);
		Test.TestTrue(Label + TEXT(": checkpoint restores the saved parameters"), SameBits(Reloaded, OtherOutput));
		Test.TestFalse(Label + TEXT(": a traversal checkpoint path is refused"), NetParameters.LoadCheckpoint(TEXT("../Escape.ckpt"), Error));
		TArray<float> AfterRefusal;
		Net.PredictWithContext(nullptr, Probe, AfterRefusal);
		Test.TestTrue(Label + TEXT(": a refused load changes nothing"), SameBits(AfterRefusal, OtherOutput));
	}

	UNeuralNetwork* MakeDense(int32 Seed, const TArray<int32>& Sizes, const TArray<ENNActivationFunction>& Activations,
		ENNOptimizer Optimizer = ENNOptimizer::SGD)
	{
		UNeuralNetwork* Network = NewObject<UNeuralNetwork>(GetTransientPackage());
		Network->SetRandomSeed(Seed);
		Network->CreateNeuralNetwork(Sizes.Num(), Sizes, Activations, Optimizer, ENNWeightInit::Xavier, ENNLossType::No_clipping, 1.0f);
		return Network;
	}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNetworkContractGenericTest,
	"DeepRL.Contracts.Network.GenericChecksPassForBothImplementations",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNetworkContractGenericTest::RunTest(const FString& Parameters)
{
	using namespace RLNetworkContractTestHelpers;
	DeleteFolder();
	AddExpectedError(TEXT("LoadModel: Rejected path"), EAutomationExpectedErrorFlags::Contains, 1);
	// UNeuralNetwork::Predict logs its existing error for the wrong-size probe; the fixture does not log.
	AddExpectedError(TEXT("FeedForward: Input size mismatch"), EAutomationExpectedErrorFlags::Contains, 1);

	// A single linear connection keeps the soft copy exactly linear in the parameters.
	UNeuralNetwork* Dense = MakeDense(1, { 2, 1 }, { ENNActivationFunction::Linear });
	UNeuralNetwork* DenseOther = MakeDense(2, { 2, 1 }, { ENNActivationFunction::Linear });
	RunGenericContractChecks(*this, TEXT("UNeuralNetwork"), *Dense, *Dense, *DenseOther, *DenseOther);

	FRLTestLinearNetwork Linear(2, 1, 3);
	FRLTestLinearNetwork LinearOther(2, 1, 4);
	RunGenericContractChecks(*this, TEXT("TestLinear"), Linear, Linear, LinearOther, LinearOther);

	// Copies between implementations are refused in both directions.
	// One pattern for both messages: "SoftCopyParametersFrom" contains "CopyParametersFrom".
	AddExpectedError(TEXT("ParametersFrom: Source implementation TestLinear"), EAutomationExpectedErrorFlags::Contains, 2);
	TestFalse(TEXT("UNeuralNetwork refuses a foreign source"), Dense->CopyParametersFrom(Linear));
	TestFalse(TEXT("UNeuralNetwork refuses a foreign soft source"), Dense->SoftCopyParametersFrom(Linear, 0.5f));
	TestFalse(TEXT("The fixture refuses a UNeuralNetwork source"), Linear.CopyParametersFrom(*Dense));
	DeleteFolder();
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRLNetworkContractEquivalenceTest,
	"DeepRL.Contracts.Network.InterfaceCallsMatchDirectCalls",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRLNetworkContractEquivalenceTest::RunTest(const FString& Parameters)
{
	using namespace RLNetworkContractTestHelpers;
	DeleteFolder();
	const TArray<int32> Sizes = { 3, 6, 2 };
	const TArray<ENNActivationFunction> Activations = { ENNActivationFunction::Tanh, ENNActivationFunction::Linear };
	UNeuralNetwork* Direct = MakeDense(17, Sizes, Activations, ENNOptimizer::Adam);
	UNeuralNetwork* ThroughInterface = MakeDense(17, Sizes, Activations, ENNOptimizer::Adam);
	IRLNetworkTraining& Training = *ThroughInterface;
	IRLNetworkParameters& ParameterAccess = *ThroughInterface;

	const TArray<TArray<float>> States = { { 0.1f, 0.2f, -0.3f }, { -0.5f, 0.4f, 0.9f } };
	const TArray<float> Probe = { 0.25f, -0.5f, 0.75f };

	TArray<float> InterfaceOutput;
	TestTrue(TEXT("Predict through the interface succeeds"), Training.PredictWithContext(nullptr, Probe, InterfaceOutput));
	TestTrue(TEXT("Predict matches"), SameBits(InterfaceOutput, Direct->Predict(Probe)));
	TestEqual(TEXT("Output size matches"), Training.GetOutputSize(), Direct->GetOutputLayerSize());
	TestEqual(TEXT("Input size matches"), Training.GetInputSize(), Direct->GetInputLayerSize());

	TestTrue(TEXT("TrainOnQBatch matches"), SameBits(
		Training.TrainOnQBatch(States, { 0, 1 }, { 0.5f, -1.0f }, { 1.0f, 0.5f }, 0.01f),
		Direct->TrainOnQBatch(States, { 0, 1 }, { 0.5f, -1.0f }, { 1.0f, 0.5f }, 0.01f)));
	TestTrue(TEXT("TrainRegressionBatch matches"), SameBits(
		Training.TrainRegressionBatch(States, { { 0.1f, 0.2f }, { -0.3f, 0.4f } }, {}, 0.01f),
		Direct->TrainRegressionBatch(States, { { 0.1f, 0.2f }, { -0.3f, 0.4f } }, {}, 0.01f)));
	TestTrue(TEXT("ComputeInputGradient matches"), SameBits(
		Training.ComputeInputGradient(Probe, { 1.0f, -2.0f }),
		Direct->ComputeInputGradient(Probe, { 1.0f, -2.0f })));
	Training.TrainWithOutputGradientBatch(States, { { 0.3f, -0.1f }, { 0.2f, 0.4f } }, 0.01f);
	Direct->TrainWithOutputGradientBatch(States, { { 0.3f, -0.1f }, { 0.2f, 0.4f } }, 0.01f);
	TestTrue(TEXT("TrainWithOutputGradientBatch leaves identical networks"), SameBits(ThroughInterface->Predict(Probe), Direct->Predict(Probe)));

	// Parameter copies delegate to CopyWeightsFrom/SoftCopyWeightsFrom.
	UNeuralNetwork* Source = MakeDense(99, Sizes, Activations, ENNOptimizer::Adam);
	UNeuralNetwork* DirectCopy = MakeDense(17, Sizes, Activations, ENNOptimizer::Adam);
	UNeuralNetwork* InterfaceCopy = MakeDense(17, Sizes, Activations, ENNOptimizer::Adam);
	TestTrue(TEXT("Soft copy through the interface succeeds"), static_cast<IRLNetworkParameters&>(*InterfaceCopy).SoftCopyParametersFrom(*Source, 0.25f));
	TestTrue(TEXT("Direct soft copy succeeds"), DirectCopy->SoftCopyWeightsFrom(Source, 0.25f));
	TestTrue(TEXT("Soft copies match"), SameBits(InterfaceCopy->Predict(Probe), DirectCopy->Predict(Probe)));
	TestTrue(TEXT("Hard copy through the interface succeeds"), static_cast<IRLNetworkParameters&>(*InterfaceCopy).CopyParametersFrom(*Source));
	TestTrue(TEXT("Hard copy reproduces the source"), SameBits(InterfaceCopy->Predict(Probe), Source->Predict(Probe)));

	// The existing validation is kept: a structural mismatch is refused.
	AddExpectedError(TEXT("CopyWeightsFrom: Network structure mismatch"), EAutomationExpectedErrorFlags::Contains, 1);
	UNeuralNetwork* Mismatched = MakeDense(5, { 3, 4, 2 }, Activations);
	TestFalse(TEXT("A mismatched copy is refused"), ParameterAccess.CopyParametersFrom(*Mismatched));

	FString Error;
	TestTrue(TEXT("SaveCheckpoint delegates to SaveModel"), ParameterAccess.SaveCheckpoint(FString(Folder) / TEXT("Dense.bin"), Error));
	UNeuralNetwork* Loaded = NewObject<UNeuralNetwork>(GetTransientPackage());
	TestTrue(TEXT("LoadCheckpoint delegates to LoadModel"), static_cast<IRLNetworkParameters&>(*Loaded).LoadCheckpoint(FString(Folder) / TEXT("Dense.bin"), Error));
	TestTrue(TEXT("The checkpoint round-trips"), SameBits(Loaded->Predict(Probe), ThroughInterface->Predict(Probe)));
	DeleteFolder();
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
