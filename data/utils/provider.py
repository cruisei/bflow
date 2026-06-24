"""数据集提供者基类 / Dataset Provider Base Class (abstract)."""
import abc


class DatasetProviderBase(abc.ABC):
    """抽象基类: 定义数据集的训练/验证/测试接口."""
    def get_train_dataset(self):
        raise NotImplementedError

    @abc.abstractmethod
    def get_val_dataset(self):
        raise NotImplementedError

    @abc.abstractmethod
    def get_test_dataset(self):
        raise NotImplementedError

    @abc.abstractmethod
    def get_nbins_context(self):
        raise NotImplementedError

    @abc.abstractmethod
    def get_nbins_correlation(self):
        raise NotImplementedError