#!/usr/bin/python3.12.3

try:

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing   import Normalizer
    from pandas.core.generic     import NDFrameT
    from sklearn.mixture         import GaussianMixture
    from cuml.ensemble           import RandomForestClassifier
    from numpy.typing            import NDArray
    from cuml.svm                import SVC
    from xgboost                 import XGBClassifier
    from typing                  import Iterator
    from psutil                  import cpu_count
    from time                    import time
    from json                    import dumps
    from cuml                    import accel
    from pandas                  import (
        concat,
        DataFrame,
    )
    from os                      import (
        path,
        listdir,
    )
    from numpy                   import (
        array,
        vstack,
    )
    from pickle                  import (
        load,
        dump,
    )
    from cupy                    import (
        _default_memory_pool,
        get_default_memory_pool,
    )
    from sklearn.metrics         import (
        f1_score,
        recall_score,
        roc_auc_score,
        accuracy_score,
        precision_score,
        average_precision_score,
    )
    
except Exception as er:
    print(er)
    exit()


class Classifier(object):

    """
    Applying wanted classification models on dataset.

    :meme: Still sno sign of free internet on iran and
    there is no choice for foreigners instead of killing
    mollas.
    """
    
    def __init__(self, path_: str) -> None:
        """
        Initializing the Classifier class.
        
        :param path_: The path of stored dataframes.
        :return:
        """

        self.cpuCores: int = cpu_count()

        self.models: dict[str, object] = {
            "RFC": self.randomForest,
            "SVC": self.supportVector,
            "GBC": self.gradientBoosting,
        }

        try:

            self.basePath: str = path_

            if path.exists(f"{self.basePath}/dataset/df/classification"):
                self.frameNames: list[str] = [df for df in listdir(f"{path_}/dataset/df/classification")]
            else:
                raise Exception("DataFrames not found check the path and be sure you build the dataset.")

        except Exception as er:
            print(er)
            exit()

    def applyClassification(self,):
        """
        Applying the Classification over different models and dataSets.

        :param:
        :return:
        """

        for model in self.models:

            print(f"Start Classification with: {model}.")
            self.models[model]()

    def loadDataSets(self,) -> Iterator[NDFrameT]:
        """
        Loading the data sets and return them into a generator.

        :param:
        :return Generator: A generator contains DataFrame objects.
        """

        for df in self.frameNames:
            
            with open(f"{self.basePath}/dataset/df/classification/{df}", "rb") as dataFrame:
                yield df, load(dataFrame)

    def trainTestValidate(self, dataSet: NDFrameT) -> dict[str, NDArray]:
        """
        Seperating the dataset to train test and validation parts.
        Key change with regression version is that in there we must
        generate some samples for class imbalance handling.

        :param dataSet: Pandas object which contains data.
        :return dict: A dictionary containing the NDArrays.
        """

        gMix: object = GaussianMixture()
        gMix.fit(vstack(dataSet[1][dataSet[1]["label"] == 0].feature))
        xSample, yLabel = gMix.sample(4164 - 1132)

        fType: str = dataSet[0]
        dataSet: NDFrameT = concat([dataSet[1], DataFrame({"feature": list(xSample), "label": list(yLabel)})], axis=0, ignore_index=True)

        lSpace: NDArray = vstack(dataSet.label)
        fSpace: NDArray = vstack(dataSet.feature)

        fTrain, fRest, lTrain, lRest = train_test_split(fSpace, lSpace, test_size=0.3, shuffle=True, random_state=42)
        fValid, fTest, lValid, lTest = train_test_split(fRest, lRest, test_size=0.5, shuffle=True, random_state=42)

        return {
            "fType": fType,
            "fTest": fTest,
            "lTest": lTest,
            "fTrain": fTrain,
            "lTrain": lTrain,
            "fValidate": fValid,
            "lValidate": lValid,
        }

    def applyAnalysis(
            self,
            mType: str,
            fType: str,
            tTime: int,
            iTime: int,
            lTest: NDArray,
            lPredict: NDArray,
            lPredictProba: NDArray,
    ) -> None:
        """
        Applying the analysis to make table from testLabel and predictedLabel.

        :param mType: Name of model which analysis will apply.
        :param fType: Name of feature type [ORB, BRISK, ...].
        :param lTest: The test label.
        :param lPredict: The predicted labels from test feature.
        :param iTime: The inference time (time spent on test).
        :param lTime: The 
        :return:
        """

        performanceParameters: dict[str, float] = {
            "model": mType,
            "featureType": fType,
            "trainTime": tTime,
            "inferenceTime": iTime,
            "accuracy": accuracy_score(lTest, lPredict),
            "precision": precision_score(lTest, lPredict),
            "recall": recall_score(lTest, lPredict),
            "F1": f1_score(lTest, lPredict),
            "ROC-AUC": roc_auc_score(lTest, lPredict),
            "PR-AUC": average_precision_score(lTest, lPredictProba[:, 1]),
        }

        with open(f"{self.basePath}/results/tables/classification.json", "a") as results:
            results.write(dumps(performanceParameters) + "\n")

        # after svaing the model and metadata must clear the vRam and reset gpu cache
        get_default_memory_pool().free_all_blocks()
        _default_memory_pool = get_default_memory_pool()

    def findBest(self, results: list[dict[str, float]]) -> dict[str, float]:
        """
        Finding best hyperparameter based on results.

        :param results: The value of each hyperparameters.
        :return dict: The best parameters after finding.
        """

        params = list(results[0].keys())[:-1]

        resultsDataFrame: NDFrameT = DataFrame(results)
    
        bestIndex: int = resultsDataFrame["score"].idxmax()

        return resultsDataFrame.loc[bestIndex, params].to_dict()

    def supportVector(self,):
        """
        Applying supportVectorClassification on dataset.

        :param:
        :return:
        """

        dataSets: Iterator[NDFrameT] = self.loadDataSets()

        hyperParameters: list[dict[str, float | str]] = [
            {"C": 0.1, "gamma": 0.001},
            {"C": 1.0, "gamma": 0.1},
            {"C": 10,  "gamma": 1.0},
        ]

        results: list[dict[str, float]] = list()

        while True:

            try:
                
                data: dict[str, NDArray] = self.trainTestValidate(next(dataSets))

                if data["fType"][-3:] != "HOG":

                    for hypep in hyperParameters:

                        print(f"Finding best hyperparameters.")

                        model = SVC(kernel="rbf", **hypep)

                        model.fit(data["fTrain"], data["lTrain"])

                        results.append({
                            **hypep,
                            "score": model.score(data["fValidate"], data["lValidate"])
                        })


                    bestModel = SVC(**self.findBest(results))

                else:

                    bestModel = SVC(probability=True)

                print(f"Start Training bestModel SVC model with {data['fType']}.")
                
                trainStart = time()
                bestModel.fit(data["fTrain"], data["lTrain"].ravel())
                trainEnd = time()
                
                infStart = time()
                lPredict = bestModel.predict(data["fTest"])
                infEnd = time()
                
                self.saveModel("SVC", data["fType"], bestModel)
                self.applyAnalysis(
                    "SVC",
                    data["fType"],
                    trainEnd - trainStart,
                    infEnd - infStart,                       
                    data["lTest"],
                    lPredict,
                    bestModel.predict_proba(data["fTest"]),
                )

                del bestModel

            except StopIteration:
                break

    def randomForest(self,):
        """
        Applying randomForestClassification on dataset.

        :param:
        :return:
        """

        dataSets: Iterator[NDFrameT] = self.loadDataSets()

        hyperParameters: list[dict[str, float | str]] = [
            {"n_estimators": 100, "max_depth": 4},
            {"n_estimators": 150, "max_depth": 8},
            {"n_estimators": 200, "max_depth": 16},
        ]

        results: list[dict[str, float]] = list()

        while True:

            try:
                
                data: dict[str, NDArray] = self.trainTestValidate(next(dataSets))

                if data["fType"][-3:] != "HOG":

                    for hypep in hyperParameters:

                        print(f"Finding best hyperparameters.")

                        model = RandomForestClassifier(**hypep)

                        model.fit(data["fTrain"], data["lTrain"])

                        results.append({
                            **hypep,
                            "score": model.score(data["fValidate"], data["lValidate"])
                        })

                    bestModel = RandomForestClassifier(**self.findBest(results))

                else:

                    bestModel = RandomForestClassifier()

                print(f"Start Training bestModel RFC model with {data['fType']}.")

                trainStart = time()
                bestModel.fit(data["fTrain"], data["lTrain"].ravel())
                trainEnd = time()
                
                infStart = time()
                lPredict = bestModel.predict(data["fTest"])
                infEnd = time()
                
                self.saveModel("RFC", data["fType"], bestModel)
                self.applyAnalysis(
                    "RFC",
                    data["fType"],
                    trainEnd - trainStart,
                    infEnd - infStart,                       
                    data["lTest"],
                    lPredict,
                    bestModel.predict_proba(data["fTest"]),
                )

                del bestModel

            except StopIteration:
                break

    def gradientBoosting(self,):
        """
        Applying gradientBoostingClassifier on dataset.

        :param:
        :return:
        """

        dataSets: Iterator[NDFrameT] = self.loadDataSets()

        hyperParameters: list[dict[str, float | str]] = [
            {"n_estimators": 100, "max_depth": 4},
            {"n_estimators": 150, "max_depth": 8},
            {"n_estimators": 200, "max_depth": 16},
        ]

        results: list[dict[str, float]] = list()

        while True:

            try:
                
                data: dict[str, NDArray] = self.trainTestValidate(next(dataSets))

                if data["fType"][-3:] != "HOG":

                    for hypep in hyperParameters:

                        print(f"Finding best hyperparameters.")

                        model = XGBClassifier(**hypep)

                        model.fit(data["fTrain"], data["lTrain"])

                        results.append({
                            **hypep,
                            "score": model.score(data["fValidate"], data["lValidate"])
                        })


                    bestModel = XGBClassifier(device="cuda", **self.findBest(results))

                else:

                    bestModel = XGBClassifier(device="cuda")

                print(f"Start Training bestModel XGB model with {data['fType']}.")

                trainStart = time()
                bestModel.fit(data["fTrain"], data["lTrain"].ravel())
                trainEnd = time()
                
                infStart = time()
                lPredict = bestModel.predict(data["fTest"])
                infEnd = time()
                
                self.saveModel("GDB", data["fType"], bestModel)
                self.applyAnalysis(
                    "GDB",
                    data["fType"],
                    trainEnd - trainStart,
                    infEnd - infStart,                       
                    data["lTest"],
                    lPredict,
                    bestModel.predict_proba(data["fTest"]),
                )

                del bestModel

            except StopIteration:
                break

    def saveModel(self, fType: str, mType: str, model: str) -> None:
        """
        Saving models to prevent retraining and computational cost.

        :param fType: Name of feature extraction time.
        :param mType: Name of model to store more readable. 
        :param model: The actuall model after applying training.
        :return:
        """

        with open(f"{self.basePath}/results/models/classification/{fType}{mType}.pkl", "wb") as _model:
            dump(model, _model)


if __name__ == "__main__":

    basePath: str = "/home/woozy/mine/cvfinal"

    obj: object = Classifier(basePath)
    
    obj.applyClassification()

