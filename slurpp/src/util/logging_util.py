from torch.utils.tensorboard import SummaryWriter


class MyTrainingLogger:
    """Tensorboard logger"""

    writer: SummaryWriter
    is_initialized = False

    def __init__(self) -> None:
        pass

    def set_dir(self, tb_log_dir):
        if self.is_initialized:
            raise ValueError("Do not initialize writer twice")
        self.writer = SummaryWriter(tb_log_dir)
        self.is_initialized = True

    def reset(self, tb_log_dir):
        """关闭当前 writer 并切换到新目录（用于多阶段训练）。"""
        if self.is_initialized:
            self.writer.close()
            self.is_initialized = False
        self.writer = SummaryWriter(tb_log_dir)
        self.is_initialized = True

    def log_dic(self, scalar_dic, global_step, walltime=None):
        for k, v in scalar_dic.items():
            self.writer.add_scalar(k, v, global_step=global_step, walltime=walltime)
        return


# global instance
tb_logger = MyTrainingLogger()
