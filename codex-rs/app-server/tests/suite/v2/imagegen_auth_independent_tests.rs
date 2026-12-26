use super::*;
use codex_login::AuthKeyringBackendKind;
use codex_login::login_with_api_key;
use pretty_assertions::assert_eq;
use test_case::test_case;

fn custom_provider(server_uri: &str) -> MockResponsesConfig {
    MockResponsesConfig::new(server_uri)
        .with_model_provider("custom-images")
        .with_provider_name("Custom Responses")
        .with_provider_config(
            "supports_websockets = false\nrequires_openai_auth = false\nenv_key = \"IMAGEGEN_TEST_API_KEY\"",
        )
}

#[test_case("api"; "API key exposes installed image tool")]
#[test_case("custom-api"; "custom Responses provider exposes installed image tool")]
#[test_case("plus"; "ChatGPT retains installed image tool")]
#[test_case("free"; "free plan retains entitlement restriction")]
#[tokio::test]
async fn installed_image_generation_exposure_preserves_entitlement_across_providers(
    auth: &str,
) -> Result<()> {
    let server = responses::start_mock_server().await;
    let response_mock = responses::mount_sse_once(
        &server,
        responses::sse(vec![
            responses::ev_assistant_message("msg-1", "Done"),
            responses::ev_completed("resp-1"),
        ]),
    )
    .await;
    let codex_home = TempDir::new()?;
    let server_uri = server.uri();
    let config = if auth == "custom-api" {
        custom_provider(&server_uri)
    } else {
        MockResponsesConfig::new(&server_uri)
            .with_model_provider("openai-custom")
            .with_provider_name("OpenAI")
            .with_provider_base_url(&format!("{server_uri}/api/codex"))
            .with_root_config(&format!("chatgpt_base_url = \"{server_uri}\""))
            .with_provider_config("supports_websockets = false\nrequires_openai_auth = true")
    };
    config
        .enable_feature(Feature::AuthIndependentTools)
        .write(codex_home.path())?;
    let api_key = match auth {
        "api" => {
            login_with_api_key(
                codex_home.path(),
                "image-tool-test-key",
                AuthCredentialsStoreMode::File,
                AuthKeyringBackendKind::default(),
            )?;
            Some("image-tool-test-key")
        }
        "custom-api" => Some("image-tool-test-key"),
        _ => {
            write_chatgpt_auth(
                codex_home.path(),
                ChatGptAuthFixture::new("image-tool-test-token").plan_type(auth),
                AuthCredentialsStoreMode::File,
            )?;
            None
        }
    };
    let env_key = if auth == "custom-api" { api_key } else { None };
    let mut mcp = TestAppServer::builder()
        .with_codex_home(codex_home.path())
        .with_env_overrides(&[("OPENAI_API_KEY", None), ("IMAGEGEN_TEST_API_KEY", env_key)])
        .build_initialized_with_timeout(DEFAULT_READ_TIMEOUT)
        .await?;
    start_image_generation_turn(&mut mcp, ThreadStartParams::default()).await?;
    timeout(
        DEFAULT_READ_TIMEOUT,
        mcp.read_stream_until_notification_message("turn/completed"),
    )
    .await??;

    let request = response_mock.single_request();
    let body = request.body_json();
    let image_tools = body["tools"]
        .as_array()
        .context("model request should advertise tools")?
        .iter()
        .filter(|tool| tool["name"] == "image_gen")
        .flat_map(|namespace| namespace["tools"].as_array().into_iter().flatten())
        .map(|tool| (&tool["type"], &tool["name"]))
        .collect::<Vec<_>>();
    let function_type = json!("function");
    let function_name = json!("imagegen");
    let expected = if auth == "free" {
        vec![]
    } else {
        vec![(&function_type, &function_name)]
    };
    assert_eq!(image_tools, expected);
    assert_eq!(
        request.header("authorization"),
        Some(format!(
            "Bearer {}",
            api_key.unwrap_or("image-tool-test-token")
        ))
    );
    Ok(())
}

#[tokio::test]
async fn custom_provider_preserves_image_service_denial() -> Result<()> {
    let server = responses::start_mock_server().await;
    Mock::given(method("POST"))
        .and(path("/v1/images/generations"))
        .and(wiremock::matchers::header(
            "authorization",
            "Bearer image-tool-test-key",
        ))
        .respond_with(ResponseTemplate::new(403).set_body_string("image service denied"))
        .expect(1)
        .mount(&server)
        .await;
    let call_id = "denied-image";
    let responses = responses::mount_sse_sequence(
        &server,
        vec![
            responses::sse(vec![
                responses::ev_response_created("resp-1"),
                responses::ev_function_call_with_namespace(
                    call_id,
                    "image_gen",
                    "imagegen",
                    r#"{"prompt":"paint a blue whale"}"#,
                ),
                responses::ev_completed("resp-1"),
            ]),
            responses::sse(vec![
                responses::ev_assistant_message("msg-1", "Image generation denied."),
                responses::ev_completed("resp-2"),
            ]),
        ],
    )
    .await;
    let codex_home = TempDir::new()?;
    custom_provider(&server.uri())
        .enable_feature(Feature::AuthIndependentTools)
        .write(codex_home.path())?;
    let mut app = TestAppServer::builder()
        .with_codex_home(codex_home.path())
        .with_env_overrides(&[
            ("OPENAI_API_KEY", None),
            ("IMAGEGEN_TEST_API_KEY", Some("image-tool-test-key")),
        ])
        .build_initialized_with_timeout(DEFAULT_READ_TIMEOUT)
        .await?;
    start_image_generation_turn(&mut app, ThreadStartParams::default()).await?;
    assert_eq!(completed_image(&mut app).await?.status, "failed");
    timeout(
        DEFAULT_READ_TIMEOUT,
        app.read_stream_until_notification_message("turn/completed"),
    )
    .await??;
    let requests = responses.requests();
    assert_eq!(requests.len(), 2);
    let (output, _) = requests[1]
        .function_call_output_content_and_success(call_id)
        .context("expected image generation failure")?;
    assert!(
        output
            .context("missing denial")?
            .contains("image service denied")
    );
    Ok(())
}
