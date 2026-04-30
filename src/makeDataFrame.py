#!/usr/bin/python3.12.3

try:

    from sklearn.decomposition import PCA
    from pandas.core.generic   import NDFrameT
    from concurrent.futures    import ThreadPoolExecutor
    from patentFreeFeatures    import ExtractFeature
    from numpy.typing          import NDArray
    from threading             import Lock
    from psutil                import cpu_count
    from pandas                import DataFrame
    from pickle                import dump
    from json                  import dumps
    from utils                 import MetaData
    from cuml                  import accel
    from time                  import time
    from tracemalloc           import (
        stop,
        start,
        get_traced_memory,
    )
    from numpy                 import (
        pad,
        vstack,
    )

except ImportError as er:
    print(er)
    exit()


class DF(object):

    """
    Making a pandas form DataFrame the feature spaces.

    :meme: There is no internet in there no one has access
    to free internet every single one forced to use molanet
    which prepared by mollas (bastards) and they sell the
    free internet per gigabyte for 1 million toman.
    """

    DATA_FRAME: list[dict[str, list]] = list()

    def __init__(self, path: str) -> None:
        """
        Initializing DF class.

        :param path: The base path of cvfinal.
        :return:
        """
        
        accel.install()

        self.lock: object = Lock()
        self.noCpus: int = cpu_count()
        self.basePath: str = path
        self.metaData: object = MetaData(path)
        self.application: list = ["c",]
        self.extractFeature: object = ExtractFeature(path)

    def extract(self,) -> None:
        """
        Extracting feature and making the Feature space.

        :param: 
        :return:
        """

        annotations: dict[str, list] = self.metaData.getAnnotations()

        for aType in self.application:

            if aType == "c":
                annotations = annotations["pneumonia"] + annotations["normal"]

                
                noAnnotations: int = len(annotations)
                step: int = noAnnotations // self.noCpus

                for fType in self.extractFeature.FEATURE_TYPES:

                        start()
                        self.startTime = time()

                        print(f"begin with {aType} --- {fType}\t", end="")
                
                        with ThreadPoolExecutor(max_workers=self.noCpus) as thread:

                            for cpu in range(self.noCpus):
                        
                                if cpu != (self.noCpus - 1):
                                    thread.submit(self.applyExtraction, fType, aType, annotations[step*cpu:step*(cpu+1)])
                                else:
                                    thread.submit(self.applyExtraction, fType, aType, annotations[step*cpu:])

                        self.reduceSpace()
                        self.saveFeature(aType, fType)
            else:
                
                for label in annotations:

                    noAnnotations: int = len(annotations[label])
                    step: int = noAnnotations // self.noCpus

                    for fType in self.extractFeature.FEATURE_TYPES:

                        start()
                        self.startTime = time()

                        print(f"begin with {label} --- {fType}\t", end="")
                
                        with ThreadPoolExecutor(max_workers=self.noCpus) as thread:

                            for cpu in range(self.noCpus):
                        
                                if cpu != (self.noCpus - 1):
                                    thread.submit(self.applyExtraction, fType, label, annotations[label][step*cpu:step*(cpu+1)])
                                else:
                                    thread.submit(self.applyExtraction, fType, label, annotations[label][step*cpu:])

                        self.reduceSpace()
                        self.saveFeature(label, fType)

    def applyExtraction(self, fType: str, label: str, annotations: list[dict]) -> None:
        """
        Applying extraction for each thread.

        :param fType: The extraction type.
        :param label: The label of patients.
        :param annotations: The annotations to apply extraction.
        :return:
        """

        for annotation in annotations:

            feature, data = self.extractFeature.FEATURE_TYPES[fType](
                label,
                annotation,
            )

            self.DATA_FRAME.append(
                {"feature": feature, "label": data}
            )

    def reduceSpace(self,) -> NDArray:
        """
        Reducing the feature space to avoid overfitting.

        :param:
        :return:
        """

        try:

            print(f"Start reducing space on {len(self.DATA_FRAME)} datas.")

            self.DATA_FRAME = DataFrame(self.DATA_FRAME)

            features = vstack(self.DATA_FRAME["feature"])

            reducedSpace = PCA().fit_transform(features)

            self.DATA_FRAME["feature"] = list(reducedSpace)

        except Exception as er:
            print(er)

    def saveFeature(self, label: str, fType: str) -> None:
        """
        Storing the extracted features persistently.

        :param label: The label of annotations.
        :param fType: The type of feature extraction method.
        :return:
        """

        with open(f"{self.basePath}/dataset/df/{label}{fType}.pkl", "wb") as persist:
            dump(self.DATA_FRAME, persist)

        _, memory = get_traced_memory()

        with open(f"{self.basePath}/results/tables/featureExtraction.json", "a") as table:
            table.write(
                dumps(
                    {
                        "label": label,
                        "fType": fType,
                        "time": f"{time() - self.startTime: .0f}s",
                        "memory": f"{memory / 2**20: .2f}MB",
                        "feature": self.DATA_FRAME.feature[0].shape if not self.DATA_FRAME.empty  else 0,
                    }
                ) + "\n")

        print(f"time: {time() - self.startTime: .0f}s, memory: {memory / 2**20: .2f}MB")

        stop()

        # at the end of each iteration lets clean the memory
        self.DATA_FRAME = []
        
if __name__ == "__main__":

    path = "/home/woozy/mine/cvfinal"

    obj = DF(path)

    obj.extract()

