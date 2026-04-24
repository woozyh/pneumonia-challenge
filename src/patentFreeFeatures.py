#!/usr/bin/python3.12.3

try:

    from os                    import path
    from numpy.typing          import NDArray
    from sklearn.preprocessing import Normalizer
    from numpy                 import (
        prod,
        zeros,
        array,
        median,
        histogram,
    )
    from skimage.feature       import (
        hog,
        local_binary_pattern,
    )
    from cv2                   import (
        imread,
        filter2D,
        medianBlur,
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

    """
    Extracting features based on available methods and challenges.

    :meme: There is no internet in there no one has access
    to free internet every single one forced to use molanet
    which prepared by mollas (bastards) and they sell the
    free internet per gigabyte for 1 million toman.
    """
    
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

        self.LAPLACE_KERNEL: NDArray = array(
            [[-1, -1, -1],
             [-1,  9, -1],
             [-1, -1, -1],]
        )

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

                img = imread(path_, IMREAD_GRAYSCALE)
                denoised = medianBlur(img, 5)
                sharpened = filter2D(denoised, -1, self.LAPLACE_KERNEL)

                return sharpened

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
            orientations=9,
            pixels_per_cell=(64, 64),
            cells_per_block=(2, 2),
            feature_vector=True,
        ).reshape(1, -1)

        return result.reshape(1, -1) if result is not None else zeros(1764).reshape(1, -1), data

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

        return median(result, axis=0).reshape(1, -1) if result is not None else zeros(32).reshape(1, -1), data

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
            method="uniform",
        )

        n_bins = 59 # sicne the method is uniform

        hist, _ = histogram(result, n_bins, range=(0, 256))

        return (hist / hist.sum()).reshape(1, -1)  if result is not None else zeros(59).reshape(1, -1), data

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

        return median(result, axis=0).reshape(1, -1) if result is not None else zeros(64).reshape(1, -1), data
    
