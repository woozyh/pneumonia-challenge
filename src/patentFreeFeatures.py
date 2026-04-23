#!/usr/bin/python3.12.3

try:

    from os                    import path
    from numpy.typing          import NDArray
    from sklearn.preprocessing import Normalizer
    from numpy                 import (
        prod,
        array,
    )
    from skimage.feature       import (
        hog,
        local_binary_pattern,
    )
    from cv2                   import (
        imread,
        warpAffine,
        ORB_create,
        BRISK_create,
        IMREAD_GRAYSCALE,
        getRotationMatrix2D,
    )

except ImportError as er:
    print(er)
    exit()


class ExtractFeature(object):

    OREINTATION_ANGLES: list[int, int] = [-25, +25]
 
    def __init__(self, basePath: str) -> None:
        """
        Initializing the Feature class.

        :param path: the image which feature must extract from it.
        :return:
        """

        self.orb = ORB_create()
        self.norm = Normalizer()
        self.brisk = BRISK_create()
        self.basePath = basePath

        self.FEATURE_TYPES: dict[str, object] = {
            "ORB": self.ORB,
            "LBP": self.LBP,
            "HOG": self.HOG,
            "BRISK": self.BRISK,
        }

        self.FEATURE_DIM: dict[str, list[int, int]] = {
            "ORB": [0, 0],
            "LBP": [0, 0],
            "HOG": [0, 0],
            "BRISK": [0, 0],
        } # list[int, int]: [maxSample, maxFeature]
        
    def readImage(self, imagePath: str) -> NDArray | None:
        """
        Reading image with constant args.

        "param imagePath": The secondary path of image which must be
        combined with self.basePath.
        "return NDArray": Turning back the read image.
        """

        try:

            path_ = f"{self.basePath}/{imagePath}"

            if path.exists(path_):
                return imread(
                    filename=path_,
                    flags=IMREAD_GRAYSCALE,
                )
            else:
                raise Exception("Termination: Image path is not valid.")

        except Exception as er:
            print(er)

    # def applyOrientation(self, image: NDArray, tMatrix: NDArray) -> NDArray:
    #     """
    #     Applying possible shearing on image while features were extracting.

    #     :param image: The image which shearing must applied.
    #     :parma tMatrix: The transformation matrix.
    #     :return NDArray: The sheared image.
    #     """

    #     result: list = list()

    #     for angeln in self.OREINTATION_ANGLES:
    #         result.append(
    #             warpAffine(src=image, m=tMatrix)
    #         )

    #     return array(result)
    
    def HOG(self, label: str, patients: dict[str, str]) -> NDArray:
        """
        Extracting feature based on HOG algorithm.

        :param label: The type of patient.
        :param patients: The info related to patients. 
        :return NDArray: The features which extracted from image.
        """
        
        path_: str = patients["path"]
        data: list[int] = self.norm.fit_transform(
            array(list(patients["data"].values())).reshape(1, -1),
        )

        result: NDArray = hog(
            self.readImage(path_),
            feature_vector=False,
        )

        return result.reshape(result.shape[0], prod(result.shape[1:])) if result is not None else array([[0,],]), data

    def ORB(self, label: str, patients: dict[str, str]) -> NDArray:
        """
        Extracting feature based on ORB algorithm.

        :param label: The type of patient.
        :param patients: The info related to patients. 
        :return NDArray: The features which extracted from image.
        """

        path_: str = patients["path"]
        data: list[int] = self.norm.fit_transform(
            array(list(patients["data"].values())).reshape(1, -1),
        )

        _, result = self.orb.detectAndCompute(
            self.readImage(path_),
            None,
        )

        return result if result is not None else array([[0,],]), data

    def LBP(self, label: str, patients: dict[str, str]) -> NDArray:
        """
        Extracting feature based on LBP algorithm.

        :param label: The type of patient.
        :param patients: The info related to patients. 
        :return NDArray: The features which extracted from image.
        """

        path_: str = patients["path"]
        data: list[int] = self.norm.fit_transform(
            array(list(patients["data"].values())).reshape(1, -1),
        )

        result: NDArray = local_binary_pattern(
            self.readImage(path_),
            P=16,
            R=2,
        )

        return result if result is not None else array([[0,],]), data

    def BRISK(self, label: str, patients: dict[str, str]) -> NDArray:
        """
        Extracting feature based on BRISK algorithm.

        :param label: The type of patient.
        :param patients: The info related to patients. 
        :return NDArray: The features which extracted from image.
        """
        
        path_: str = patients["path"]
        data: list[int] = self.norm.fit_transform(
            array(list(patients["data"].values())).reshape(1, -1),
        )

        _, result = self.brisk.detectAndCompute(
            self.readImage(path_),
            None,
        )

        return result if result is not None else array([[0,],]), data
    
