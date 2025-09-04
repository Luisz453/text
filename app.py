from flask import Flask, request, jsonify
import gpt_2_simple as gpt2
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

app = Flask(__name__)

model_name = "124M"

#Almacena la sesión y el grafo
sess = gpt2.start_tf_sess()
gpt2.load_gpt2(sess, model_name=model_name)
graph = tf.get_default_graph()


@app.route("/generate", methods=["POST"])
def generate_text():
    data = request.get_json()
    prompt = data.get("prompt", "")
    length = data.get("length", 100)

    with graph.as_default():
        with sess.as_default():
            text = gpt2.generate(
                sess,
                model_name=model_name,
                prefix=prompt,
                length=length,
                return_as_list=True
            )[0]

    return jsonify({"output": text})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

