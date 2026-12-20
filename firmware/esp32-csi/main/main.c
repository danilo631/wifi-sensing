#include <stdbool.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#define CSI_MAX_BYTES 612
#define CSI_QUEUE_LENGTH 8
#define CSI_LINE_SIZE 4096

typedef struct {
    uint64_t timestamp_us;
    int8_t rssi;
    int8_t noise_floor;
    uint8_t channel;
    uint16_t length;
    bool first_word_invalid;
    int8_t data[CSI_MAX_BYTES];
} csi_sample_t;

static QueueHandle_t csi_queue;
static volatile uint32_t dropped_packets;
static bool csi_enabled;

static void csi_receive_callback(void *context, wifi_csi_info_t *info)
{
    (void)context;
    if (info == NULL || info->buf == NULL || info->len <= 0 ||
        info->len > CSI_MAX_BYTES) {
        return;
    }

    csi_sample_t sample = {
        .timestamp_us = (uint64_t)esp_timer_get_time(),
        .rssi = info->rx_ctrl.rssi,
        .noise_floor = info->rx_ctrl.noise_floor,
        .channel = (uint8_t)info->rx_ctrl.channel,
        .length = (uint16_t)info->len,
        .first_word_invalid = info->first_word_invalid,
    };
    memcpy(sample.data, info->buf, sample.length);
    if (xQueueSend(csi_queue, &sample, 0) != pdTRUE) {
        dropped_packets++;
    }
}

static void csi_output_task(void *argument)
{
    (void)argument;
    csi_sample_t sample;
    uint32_t reported_drops = 0;

    while (true) {
        if (xQueueReceive(csi_queue, &sample, pdMS_TO_TICKS(1000)) == pdTRUE) {
            char line[CSI_LINE_SIZE];
            int used = snprintf(
                line,
                sizeof(line),
                "CSI2,%llu,%d,%u,%d,%u,%u",
                (unsigned long long)sample.timestamp_us,
                sample.rssi,
                (unsigned int)sample.channel,
                sample.noise_floor,
                (unsigned int)sample.length,
                sample.first_word_invalid ? 1U : 0U
            );
            if (used < 0 || (size_t)used >= sizeof(line)) {
                continue;
            }

            for (uint16_t index = 0; index < sample.length; index++) {
                int written = snprintf(
                    line + used,
                    sizeof(line) - (size_t)used,
                    ",%d",
                    sample.data[index]
                );
                if (written < 0 || (size_t)written >= sizeof(line) - (size_t)used) {
                    used = -1;
                    break;
                }
                used += written;
            }
            if (used >= 0) {
                printf("%s\n", line);
            }
        }

        uint32_t current_drops = dropped_packets;
        if (current_drops != reported_drops) {
            printf("CSI_DROP,%" PRIu32 "\n", current_drops - reported_drops);
            reported_drops = current_drops;
        }
    }
}

static void enable_csi(void)
{
    if (csi_enabled) {
        return;
    }

    wifi_csi_config_t csi_config = {
        .lltf_en = true,
        .htltf_en = true,
        .stbc_htltf2_en = true,
        .ltf_merge_en = true,
        .channel_filter_en = false,
        .manu_scale = false,
        .shift = 0,
    };

    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(csi_receive_callback, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    csi_enabled = true;
    ESP_LOGI("wifisense", "CSI ativo; aguardando pacotes no canal do ponto de acesso");
}

static void wifi_event_handler(
    void *argument,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data
)
{
    (void)argument;
    (void)event_data;

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        ESP_ERROR_CHECK(esp_wifi_connect());
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        csi_enabled = false;
        ESP_LOGW("wifisense", "Wi-Fi desconectado; tentando reconectar");
        ESP_ERROR_CHECK(esp_wifi_connect());
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        enable_csi();
    }
}

static void wifi_start(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t init_config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init_config));
    ESP_ERROR_CHECK(
        esp_event_handler_register(
            WIFI_EVENT,
            ESP_EVENT_ANY_ID,
            wifi_event_handler,
            NULL
        )
    );
    ESP_ERROR_CHECK(
        esp_event_handler_register(
            IP_EVENT,
            IP_EVENT_STA_GOT_IP,
            wifi_event_handler,
            NULL
        )
    );

    wifi_config_t wifi_config = {0};
    snprintf(
        (char *)wifi_config.sta.ssid,
        sizeof(wifi_config.sta.ssid),
        "%s",
        CONFIG_WIFI_SENSING_SSID
    );
    snprintf(
        (char *)wifi_config.sta.password,
        sizeof(wifi_config.sta.password),
        "%s",
        CONFIG_WIFI_SENSING_PASSWORD
    );

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
}

void app_main(void)
{
    ESP_ERROR_CHECK(nvs_flash_init());
    csi_queue = xQueueCreate(CSI_QUEUE_LENGTH, sizeof(csi_sample_t));
    if (csi_queue == NULL) {
        ESP_LOGE("wifisense", "Não foi possível alocar a fila CSI");
        return;
    }
    if (xTaskCreate(csi_output_task, "csi_output", 8192, NULL, 5, NULL) != pdPASS) {
        ESP_LOGE("wifisense", "Não foi possível iniciar a tarefa de saída CSI");
        return;
    }
    wifi_start();
}
