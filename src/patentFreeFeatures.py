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
        createCLAHE,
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
        self.clahe = createCLAHE(clipLimit=2.5, tileGridSize=(12, 12))

        self.LABELS: dict[str, int] = {
            "normal": 0,
            "pneumonia": 1,
        }
        self.FEATURE_TYPES: dict[str, object] = {
            #"ORB": self.ORB,
            #"LBP": self.LBP,
            "HOG": self.HOG,
            #"BRISK": self.BRISK,
        }

    def readImage(self, aType: str, data: NDArray, imagePath: str) -> NDArray | None:
        """
        Reading image with constant args.

        :param imagePath: The secondary path of image which must be
        combined with self.basePath.
        :return NDArray: Turning back the read image.
        """

        try:

            path_ = f"{self.basePath}/{imagePath}"

            if path.exists(path_):

                img = self.clahe.apply(imread(path_, IMREAD_GRAYSCALE))

                if aType == "c":
                    return img[data[0]: data[0]+data[2], data[1]: data[1]+data[3]]
                else:
                    return img

            else:
                raise Exception("Termination: Image path is not valid.")

        except Exception as er:
            print(er)

    def applyOrientation(self, image: NDArray, tMatrix: NDArray) -> NDArray:
        """
        Applying possible shearing on image while features were extracting.

        :param image: The image which shearing must applied.
        :parma tMatrix: The transformation matrix.
        :return NDArray: The sheared image.
        """

        result: list = list()

        for angeln in self.OREINTATION_ANGLES:
            result.append(
                warpAffine(src=image, m=tMatrix)
            )

        return array(result)
    
    def HOG(self, label: str, patients: dict[str, str]) -> NDArray:
        """
        Extracting feature based on HOG algorithm.

        :param label: The type of patient.
        :param patients: The info related to patients. 
        :return NDArray: The features which extracted from image.
        """
        
        path_: str = patients["path"]
        data: list[int] = array(
            list(patients["data"].values()),
        ).reshape(1, -1)

        # applying the crop approach with random size is not a good idea soo pass is to garbage.
        if label == "c":
            result: NDArray = hog(
                self.readImage("r", data[0], path_),
                orientations=9,
                pixels_per_cell=(64, 64),
                cells_per_block=(2, 2),
                feature_vector=True,
            ).reshape(1, -1)

            return result.reshape(1, -1) if result is not None else zeros(1764).reshape(1, -1), self.LABELS[path_.split("/")[1]]
            
        else:

            result: NDArray = hog(
                self.readImage(label, path_),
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
        data: list[int] = array(
            list(patients["data"].values()),
        ).reshape(1, -1)

        _, result = self.orb.detectAndCompute(
            self.readImage(label, data[0], path_),
            None,
        )

        if label == "c":
            return median(result, axis=0).reshape(1, -1) if result is not None else zeros(32).reshape(1, -1), self.LABELS[path_.split("/")[1]]
            
        else:
            return median(result, axis=0).reshape(1, -1) if result is not None else zeros(32).reshape(1, -1), data

    def LBP(self, label: str, patients: dict[str, str]) -> NDArray:
        """
        Extracting feature based on LBP algorithm.

        :param label: The type of patient.
        :param patients: The info related to patients. 
        :return NDArray: The features which extracted from image.
        """

        path_: str = patients["path"]
        data: list[int] = array(
            list(patients["data"].values()),
        ).reshape(1, -1)

        result: NDArray = local_binary_pattern(
            self.readImage(label, data[0], path_),
            P=16,
            R=2,
            method="uniform",
        )

        n_bins = 59 # sicne the method is uniform

        hist, _ = histogram(result, n_bins, range=(0, 256))

        if label == "c":
            return (hist / hist.sum()).reshape(1, -1) if result is not None else zeros(59).reshape(1, -1), self.LABELS[path_.split("/")[1]]
            
        else:
            return (hist / hist.sum()).reshape(1, -1)  if result is not None else zeros(59).reshape(1, -1), data

    def BRISK(self, label: str, patients: dict[str, str]) -> NDArray:
        """
        Extracting feature based on BRISK algorithm.

        :param label: The type of patient.
        :param patients: The info related to patients. 
        :return NDArray: The features which extracted from image.
        """

        path_: str = patients["path"]
        data: list[int] = array(
            list(patients["data"].values()),
        ).reshape(1, -1)

        _, result = self.brisk.detectAndCompute(
            self.readImage(label, data[0], path_),
            None,
        )

        if label == "c":
            return median(result, axis=0).reshape(1, -1) if result is not None else zeros(64).reshape(1, -1), self.LABELS[path_.split("/")[1]]
            
        else:
            return median(result, axis=0).reshape(1, -1) if result is not None else zeros(64).reshape(1, -1), data

