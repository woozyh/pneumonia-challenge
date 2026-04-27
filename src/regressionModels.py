#!usr/bin/python3.12.3

try:

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing   import Normalizer
    from sklearn.multioutput     import MultiOutputRegressor
    from pandas.core.generic     import NDFrameT
    from cuml.ensemble           import RandomForestRegressor
    from numpy.typing            import NDArray
    from cuml.svm                import SVR
    from xgboost                 import XGBRegressor
    from pandas                  import DataFrame
    from typing                  import Iterator
    from psutil                  import cpu_count
    from numpy                   import vstack
    from time                    import time
    from json                    import dumps
    from cuml                    import accel
    from os                      import (
        path,
        listdir,
    )
    from pickle                  import (
        load,
        dump,
    )
    from cuml.metrics            import (
        mean_squared_error,
        mean_absolute_error,
    )
    from cupy                    import (
        _default_memory_pool,
        get_default_memory_pool,
    )

except ImportError as er:
    print(er)
    exit()


class Regression(object):
    
    """
    Applying some regressions on dataframe to compare different methods.

    :meme: Even their mollanet is not working (2026-4-25).
    """

    def __init__(self, path_) -> None:
        """
        Initializing the Regression class. First check that the path_
        is exists then find the pneumonia ones since we do not need
        normal samples in there.
        
        :param path_: The path of stored dataframes.
        :return:
        """

        self.cpuCores: int = cpu_count()

        self.models: dict[str, object] = {
            "RFR": self.randomForest,
            "SVR": self.supportVector,
            "GBR": self.gradientBoosting,
        }

        try:

            self.basePath: str = path_

            if path.exists(f"{self.basePath}/dataset/df"):
                self.frameNames: list[str] = [df for df in listdir(f"{path_}/dataset/df/") if df[0] != 'n']
            else:
                raise Exception("DataFrames not found check the path and be sure you build the dataset.")

        except Exception as er:
            print(er)
            exit()

    def applyRegression(self,) -> None:
        """
        Applying the Regression over different models and dataSets.

        :param:
        :return:
        """

        for model in self.models:

            print(f"Start Regression with: {model}.")
            self.models[model]()

    def loadDataSets(self,) -> Iterator[NDFrameT]:
        """
        Loading the data sets and return them into a generator.

        :param:
        :return Generator: A generator contains DataFrame objects.
        """

        for df in self.frameNames:
            
            with open(f"{self.basePath}/dataset/df/{df}", "rb") as dataFrame:
                yield df, load(dataFrame)

    def trainTestValidate(self, dataSet: NDFrameT) -> dict[str, NDArray]:
        """
        Seperating the dataset to train test and validation parts.

        :param dataSet: Pandas object which contains data.
        :return dict: A dictionary containing the NDArrays.
        """

        fType: str = dataSet[0]
        dataSet: NDFrameT = dataSet[1]
        
        fSpace: NDArray = vstack(dataSet.feature)
        lSpace: NDArray = Normalizer().fit_transform(vstack(dataSet.label))

        fTrain, fRest, lTrain, lRest = train_test_split(fSpace, lSpace, test_size=0.3, shuffle=False)
        fValid, fTest, lValid, lTest = train_test_split(fRest, lRest, test_size=0.5, shuffle=False)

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
    ) -> None:
        """
        Applying the analysis to make table from testLabel and predictedLabel.

        :param mType: Name of model which analysis will apply.
        :param fType: Name of feature type [ORB, BRISK, ...].
        :param lTest: The test label.
        :param pLabel: The predicted labels from test feature.
        :param iTime: The inference time (time spent on test).
        :param lTime: The 
        :return:
        """

        lTest = lTest
        lPredict = lPredict

        performanceParameters: dict[str, float] = {
            "model": mType,
            "featureType": fType,
            "trainTime": tTime,
            "inferenceTime": iTime,
            "MSE": mean_squared_error(lTest, lPredict, multioutput="uniform_average"),
            "MAE": mean_absolute_error(lTest, lPredict, multioutput="uniform_average"),
            "IoU@0.4": "N/A",
            "IoU@0.5": "N/A",
        }

        with open(f"{self.basePath}/results/tables/{mType}-{fType}.json", "a") as results:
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

    def supportVector(self,) -> None:
        """
        Applying SVR on dataSets.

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

                        model = MultiOutputRegressor(SVR(kernel="rbf", **hypep), n_jobs=self.cpuCores - 1)

                        model.fit(data["fTrain"], data["lTrain"])

                        results.append({
                            **hypep,
                            "score": model.score(data["fValidate"], data["lValidate"])
                        })


                    bestModel = MultiOutputRegressor(SVR(kernel="rbf", **self.findBest(results)))

                else:
                    bestModel = MultiOutputRegressor(SVR(kernel="rbf"), n_jobs=self.cpuCores - 1)

                print(f"Start Training bestModel SVR model with {data['fType']}.")
                
                trainStart = time()
                bestModel.fit(data["fTrain"], data["lTrain"])
                trainEnd = time()
                
                infStart = time()
                lPredict = bestModel.predict(data["fTest"])
                infEnd = time()
                
                self.saveModel("SVR", data["fType"], bestModel)
                self.applyAnalysis(
                    "SVR",
                    data["fType"],
                    trainEnd - trainStart,
                    infEnd - infStart,                       
                    data["lTest"],
                    lPredict,
                )

                del bestModel

            except StopIteration:
                break

    def randomForest(self,) -> None:
        """
        Applying RandomForestRegressor on dataSets.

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

                        model = MultiOutputRegressor(RandomForestRegressor(**hypep), n_jobs=self.cpuCores - 1)

                        model.fit(data["fTrain"], data["lTrain"])

                        results.append({
                            **hypep,
                            "score": model.score(data["fValidate"], data["lValidate"])
                        })

                    bestModel = MultiOutputRegressor(RandomForestRegressor(**self.findBest(results)))

                else:
                    bestModel = MultiOutputRegressor(RandomForestRegressor(), n_jobs=self.cpuCores - 1)

                print(f"Start Training bestModel RFR model with {data['fType']}.")

                trainStart = time()
                bestModel.fit(data["fTrain"], data["lTrain"])
                trainEnd = time()
                
                infStart = time()
                lPredict = bestModel.predict(data["fTest"])
                infEnd = time()
                
                self.saveModel("RFR", data["fType"], bestModel)
                self.applyAnalysis(
                    "RFR",
                    data["fType"],
                    trainEnd - trainStart,
                    infEnd - infStart,                       
                    data["lTest"],
                    lPredict,
                )

                del bestModel

            except StopIteration:
                break
        
    def gradientBoosting(self,) -> None:
        """
        Applying GradientBoostingRegressor on dataSets.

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

                        model = MultiOutputRegressor(XGBRegressor(**hypep), n_jobs=self.cpuCores - 1)

                        model.fit(data["fTrain"], data["lTrain"])

                        results.append({
                            **hypep,
                            "score": model.score(data["fValidate"], data["lValidate"])
                        })


                    bestModel = MultiOutputRegressor(XGBRegressor(device="cuda", **self.findBest(results)))

                else:
                    bestModel = MultiOutputRegressor(XGBRegressor(device="cuda"), n_jobs=self.cpuCores - 1)

                print(f"Start Training bestModel XGB model with {data['fType']}.")

                trainStart = time()
                bestModel.fit(data["fTrain"], data["lTrain"])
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
                )

                del bestModel

            except StopIteration:
                break

    def saveModel(self, fType:str, mType: str, model: str) -> None:
        """
        Saving models to prevent retraining and computational cost.

        :param fType: Name of feature extraction time.
        :param mType: Name of model to store more readable. 
        :param model: The actuall model after applying training.
        :return:
        """

        with open(f"{self.basePath}/results/models/{fType}{mType}.pkl", "wb") as _model:
            dump(model, _model)


if __name__ == "__main__":

    basePath: str = "/home/woozy/mine/cvfinal"

    obj: object = Regression(basePath)

    obj.applyRegression()

