import torch
import torch.utils.data as Data
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from model import GoodLeNet, Inception
from PIL import Image

def test_data_process():#处理训练集和验证集
    # 定义数据集路径
    ROOT_TRARN = r'data/test'

    # 归一化方法
    normalize = transforms.Normalize(mean=[0.162, 0.151, 0.138], std=[0.058, 0.052, 0.048])
    # 定义数据集处理方法
    test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])

    # 加载数据集, 会根据文件夹命名自动分配标签
    test_data = ImageFolder(root=ROOT_TRARN, transform=test_transform)


    test_loader = Data.DataLoader(dataset=test_data,
                                   batch_size=1,
                                   shuffle=True,
                                   num_workers=0)

    return test_loader

def test_model_process(model, test_loader):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)

    #初始化参数
    test_acc = 0.0
    test_num = 0

    with torch.no_grad():
        for test_data_x, test_data_y in test_loader:
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)

            model.eval()

            output = model(test_data_x)

            pre_label = torch.argmax(output, dim = 1)

            test_acc += torch.sum(pre_label == test_data_y.data)
            test_num += test_data_x.size(0)
    #计算准确率
    test_accs = test_acc.double().item() / test_num

    print("测试的准确率为：",test_accs)

if __name__ == "__main__":
    model = GoodLeNet(Inception)

    #模型序列化
    model.load_state_dict(torch.load("best_model.pth"))

    test_loader = test_data_process()
    test_model_process(model, test_loader)

    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # model = model.to(device)
    #
    # classes = ['猫', '狗']
    # with torch.no_grad():
    #     for b_x, b_y in test_loader:
    #         b_x = b_x.to(device)
    #         b_y = b_y.to(device)
    #
    #         #设置模型为验证模式
    #         model.eval()
    #         output = model(b_x)
    #         pre_label = torch.argmax(output, dim=1) #张量的模式
    #         result = pre_label.item()
    #         label = b_y.item()
    #
    #         print("预测值：",classes[result],"-----------","真实值：",classes[label])
    # image = Image.open('test.png')

    # # 归一化方法
    # normalize = transforms.Normalize(mean=[0.162, 0.151, 0.138], std=[0.058, 0.052, 0.048])
    # # 定义数据集处理方法
    # test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    # image = test_transform(image)

    # #添加批次维度
    # image = image.unsqueeze(0)

    # with torch.no_grad():
    #     model.eval()
    #     image = image.to(device)
    #     output = model(image)
    #     pre_label = torch.argmax(output, dim=1)
    # print(pre_label)