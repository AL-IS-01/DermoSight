import os
import tkinter as tk
from tkinter import scrolledtext, filedialog
from dashscope import MultiModalConversation

def main():
    root = tk.Tk()
    root.title("大模型分析")

    # 创建聊天显示区域
    chat_display = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=80, height=20)
    chat_display.pack(pady=10)

    # 创建输入框
    input_entry = tk.Entry(root, width=70)
    input_entry.pack(pady=5)

    # 全局变量
    messages = []
    local_path = ""

    # 初始化时添加预设的关键词或上下文信息
    def initialize_context():
        # 示例：添加一个系统提示（system prompt）或关键词
        messages.append({
            'role': 'system',  # 系统角色
            'content': '你是一个专业的皮肤病医生，请根据用户输入提供详细的分析。'
        })
        # 如果需要添加更多关键词，可以在这里继续追加
        messages.append({
            'role': 'user',
            'content': [{'text': '关键词1: 色素性沉积皮肤病'}, {'text': '关键词2: 医学角度分析'}]
        })

    initialize_context()  # 在程序启动时初始化上下文

    def add_image():
        nonlocal local_path
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])
        if file_path:
            local_path = file_path
            chat_display.insert(tk.END, f"已选择图片: {local_path}\n")

    def send_message():
        nonlocal local_path
        reasoning_content = ""
        answer_content = ""
        is_answering = False
        
        user_input = input_entry.get()
        if not user_input and not local_path:
            chat_display.insert(tk.END, "请先输入消息或选择图片\n")
            return
            
        if local_path:
            image_path = f"file://{local_path}"
            messages.append({
                'role': 'user',
                'content': [
                    {'image': image_path},
                    {'text': user_input if user_input else '分析图片'}
                ]
            })
            local_path = ""
        elif user_input:
            messages.append({
                'role': 'user',
                'content': [{'text': user_input}]
            })

        try:
            response = MultiModalConversation.call(
                api_key=os.getenv('DASHSCOPE_API_KEY'),
                model="qvq-max",
                messages=messages,
                stream=True,
            )

            chat_display.insert(tk.END, "=" * 20 + "思考过程" + "=" * 20 + "\n")

            for chunk in response:
                message = chunk.output.choices[0].message
                reasoning_content_chunk = message.get("reasoning_content", None)

                if (not message.content and reasoning_content_chunk == ""):
                    pass
                else:
                    if reasoning_content_chunk is not None and not message.content:
                        chat_display.insert(tk.END, reasoning_content_chunk)
                        reasoning_content += reasoning_content_chunk
                    elif message.content:
                        if not is_answering:
                            chat_display.insert(tk.END, "\n" + "=" * 20 + "完整回复" + "=" * 20 + "\n")
                            is_answering = True
                        chat_display.insert(tk.END, message.content[0]["text"])
                        answer_content += message.content[0]["text"]
                chat_display.see(tk.END)
                root.update()

        except Exception as e:
            chat_display.insert(tk.END, f"发生错误: {e}\n")

        input_entry.delete(0, tk.END)

    # 创建按钮
    button_frame = tk.Frame(root)
    button_frame.pack(pady=5)
    
    add_image_button = tk.Button(button_frame, text="添加图片", command=add_image)
    add_image_button.pack(side=tk.LEFT, padx=5)
    
    send_button = tk.Button(button_frame, text="发送", command=send_message)
    send_button.pack(side=tk.LEFT, padx=5)

    root.mainloop()

if __name__ == "__main__":
    main()

# 如果您需要打印完整思考过程与完整回复，请将以下代码解除注释后运行
# print("=" * 20 + "完整思考过程" + "=" * 20 + "\n")
# print(f"{reasoning_content}")
# print("=" * 20 + "完整回复" + "=" * 20 + "\n")
# print(f"{answer_content}")