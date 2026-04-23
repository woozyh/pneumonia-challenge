#!/usr/bin/python3.12.3

try:

    from pandas.core.generic import NDFrameT
    from concurrent.futures  import ThreadPoolExecutor
    from numpy.typing        import NDArray
    from threading           import Lock
    from psutil              import cpu_count
    from pandas              import DataFrame
    from pickle              import dump
    from numpy               import pad
    from getData             import MetaData
    from patentFreeFeatures  import ExtractFeature
    from cuml                import decomposition

except ImportError as er:
    print(er)
    exit()


class DF(object):

    DATA_FRAME: list[dict[str, list]] = list()

    def __init__(self, path: str) -> None:
        """
        Initializing DF class.

        :param path: The base path of cvfinal.
        :return:
        """

        self.pca: object = decomposition.PCA()
        self.lock: object = Lock()
        self.noCpus: int = cpu_count()
        self.basePath: str = path
        self.metaData: object = MetaData(path)
        self.extractFeature: object = ExtractFeature(path)

    def extract(self,) -> None:
        """
        Extracting feature and making the Feature space.

        :param: 
        :return:
        """

        annotations: dict[str, list] = self.metaData.getAnnotations()
        
        for label in annotations:

            self.DATA_FRAME = list()
            self.featureDim = self.extractFeature.FEATURE_DIM.copy()

            noAnnotations: int = len(annotations[label])
            step: int = noAnnotations // self.noCpus

            for fType in self.extractFeature.FEATURE_TYPES:

                print(f"begin with {label} --- {fType}")

                with ThreadPoolExecutor(max_workers=self.noCpus) as thread:

                    for cpu in range(self.noCpus):
                        
                        if cpu != (self.noCpus - 1):
                            thread.submit(self.applyExtraction, fType, label, annotations[label][step*cpu:step*(cpu+1)])
                        else:
                            thread.submit(self.applyExtraction, fType, label, annotations[label][step*cpu:])

                noFrames: int = len(self.DATA_FRAME)
                index: int = noFrames // self.noCpus

                with ThreadPoolExecutor(max_workers=self.noCpus) as thread:

                    for cpu in range(self.noCpus):

                        if cpu != (self.noCpus - 1):
                            thread.submit(self.reduceSpace, fType, (index*cpu, index*(cpu+1)))
                        else:
                            thread.submit(self.reduceSpace, fType, (index*cpu, len(self.DATA_FRAME)))
          
                self.save(label, fType)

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
            
            self.setFeatureDim(fType, feature.shape)
            
    def setFeatureDim(self, fType: str, shape: tuple) -> None:
        """
        Setting the value related to feature dimension.

        :param fType: The feature extraction type.
        :param shape: The (width, height).
        :return:
        """

        with self.lock:
            self.featureDim[fType][0] = shape[0] if shape[0] > self.featureDim[fType][0] else self.featureDim[fType][0]
            self.featureDim[fType][1] = shape[1] if shape[1] > self.featureDim[fType][1] else self.featureDim[fType][1]

    def padding(self, maxDim: list[int, int], fSpace: NDArray) -> NDArray:
        """
        Apply padding due to the featureDim.

        :param maxDim: The max dimension of featur space (maxSample, maxFeature).
        :param fSpace: The feature space which the padding must be applied.
        :return NDArray: The new padded array.
        """

        fSpaceDim: tuple = fSpace.shape

        top: int = (maxDim[0] - fSpaceDim[0]) // 2
        bottom: int = (maxDim[0] - fSpaceDim[0]) - top
        left: int = (maxDim[1] - fSpaceDim[1]) // 2
        right: int = (maxDim[1] - fSpaceDim[1]) - left

        return pad(fSpace, pad_width=((top, bottom), (left, right)), mode="edge")

    def reduceSpace(self, fType: str, fIndex: tuple[int, int]) -> NDArray:
        """
        Reducing the feature space to avoid overfitting.

        :param fType: The feature extraction type.
        :param fIndex: The index of frame for current round of computation.
        :return NDArray: Throw back the reduced feature space.
        """

        try:

            for index in range(len(self.DATA_FRAME[fIndex[0]:fIndex[1]])):

                paddedFeatureSpace = self.padding(
                    self.featureDim[fType],
                    self.DATA_FRAME[index]["feature"],
                )

                self.DATA_FRAME[index]["feature"] = self.pca.fit_transform(paddedFeatureSpace)
                
        except Exception as er:
            print(er)

    def save(self, label: str, fType: str) -> None:
        """
        Storing the extracted features persistently.

        :param label: The label of annotations.
        :param fType: The type of feature extraction method.
        :return:
        """

        with open(f"{self.basePath}/dataset/df/{label}{fType}.woozy", "wb") as persist:
            dump(DataFrame(self.DATA_FRAME), persist)

        del self.DATA_FRAME
        del self.extractFeature.FEATURE_TYPES

if __name__ == "__main__":

    path = "/home/woozy/mine/cvfinal"

    obj = DF(path)

    obj.extract()

