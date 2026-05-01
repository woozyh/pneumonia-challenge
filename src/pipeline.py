#!/usr/bin/python3.12.3


try:

    from cuml                 import accel
    from makeDataFrame        import DF
    from regressionModels     import Regression
    from classificationModels import Classifier

except Exception as er:
    print(er)
    exit()


class Pipeline(object):

    """
    Pipelining entire processing at once sequentialy.

    :meme: No meme.
    """

    def __init__(self, path_: str) -> None:
        """
        Initializing Pipeline class.

        :param:
        :return:
        """

        try:
            accel.install()

            self.feature: str = DF(path_)
            self.regression: object = Regression(path_)
            self.classifier: object = Classifier(path_)

        except Exception as er:
            print(er)
            exit()

    def applyPipeline(self,) -> None:
        """
        Applying pipeline to process.

        :param:
        :return:
        """

        try:

            print("Begin with feature extraction.")
            self.feature.applyExtraction()

            print("Applying regression on features.")
            self.regression.applyRegression()

            print("Applying classification on features.")
            self.classifier.applyClassification()

            print("End of pipeline.")

        except Exception as er:
            print(f"{er}\nForcely exiting.")
            exit()

if __name__ == "__main__":

    basePath: str = "/home/woozy/mine/cvfinal"

    obj = Pipeline(basePath)

    obj.applyPipeline()

