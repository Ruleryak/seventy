"""The reasoning of a reply goes out as reasoning (vLLM's current name, which Mistral 5 Nano's model card reads) and
reasoning_content (the earlier name), in whole and streamed responses; a request may send an earlier reply's
reasoning under either name, and chat templates read it as reasoning_content."""

from seventy.api.chat import ChatTemplate, template_messages


def test_templates_read_either_name(tmp_path):
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning": "r1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "b", "reasoning": "x", "reasoning_content": "r2"}]
    out = template_messages(msgs)
    assert out[1]["reasoning_content"] == "r1" and "reasoning_content" not in msgs[1]
    assert out[3]["reasoning_content"] == "r2" and out[0] is msgs[0]
    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.role }}:{{ m.reasoning_content or '' }}|{{ m.content }};{% endfor %}")
    assert ChatTemplate(tmp_path).render(msgs) == "user:|q;assistant:r1|a;user:|q2;assistant:r2|b;"
