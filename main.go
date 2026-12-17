package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"runtime/debug"
	"strings"
	"syscall"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
	"github.com/ikhsan3adi/gemini-web2api/internal/server"
)

var Version = "dev"

func resolveVersion() string {
	if Version != "" && Version != "dev" {
		return Version
	}
	if info, ok := debug.ReadBuildInfo(); ok && info.Main.Version != "" && info.Main.Version != "(devel)" {
		return info.Main.Version
	}
	return Version
}

func main() {
	currentVersion := resolveVersion()

	portFlag := flag.Int("port", 0, "Server port")
	configFlag := flag.String("config", "", "Config file path")
	cookieFlag := flag.String("cookie-file", "", "Cookie file path")
	proxyFlag := flag.String("proxy", "", "HTTP proxy URL")
	impersonateFlag := flag.String("impersonate", "", "TLS impersonation profile")
	versionFlag := flag.Bool("version", false, "Show version")
	flag.Parse()

	if *versionFlag {
		fmt.Printf("gemini-web2api %s\n", currentVersion)
		os.Exit(0)
	}

	configPath := *configFlag
	if configPath == "" {
		configPath = os.Getenv("GEMINI_WEB2API_CONFIG")
	}
	if configPath == "" {
		configPath = config.Find()
	}

	cfg, err := config.Load(configPath)
	if err != nil && configPath != "" {
		log.Printf("Warning: failed to load config from %s: %v", configPath, err)
	}

	if *portFlag != 0 {
		cfg.Port = *portFlag
	}
	if *cookieFlag != "" {
		cfg.CookieFile = *cookieFlag
	}
	if len(cfg.CookieFiles) == 0 && cfg.CookieFile == "" {
		cfg.CookieFile = config.FindCookie()
	}
	if *proxyFlag != "" {
		cfg.Proxy = *proxyFlag
	}
	if *impersonateFlag != "" {
		cfg.Impersonate = *impersonateFlag
	}

	app := server.New(cfg, currentVersion)

	// Blocking BL refresh at startup - never fail boot on error.
	if newBL, changed, blErr := app.Gem.UpdateBLIfNeeded(); blErr != nil {
		log.Printf("BL auto-update failed (non-fatal): %v", blErr)
	} else if changed {
		log.Printf("BL auto-updated: %s -> %s", cfg.GeminiBL, newBL)
	}

	app.Gem.EnsureModelsDiscovered()

	cookieFiles := cfg.EffectiveCookieFiles()
	if len(cookieFiles) > 0 && app.Gem.HasValidCookies() {
		if capVal, hasXSRF := app.Gem.AccountCapacity(), app.Gem.HasXSRF(); capVal <= 1 || !hasXSRF {
			log.Printf("Startup cookie check: capacity=%d, has_xsrf=%v; refreshing cookies and re-running otAQ7b...", capVal, hasXSRF)
			if _, refreshErr := app.Gem.RefreshStartupIfNeeded(context.Background()); refreshErr != nil {
				log.Printf("WARNING: Startup cookie refresh failed (non-fatal): %v", refreshErr)
			} else {
				log.Printf("Startup cookie refresh complete (capacity=%d, has_xsrf=%v, models=%d)",
					app.Gem.AccountCapacity(), app.Gem.HasXSRF(), len(app.Gem.DiscoveredModels()))
			}
		}
	}

	if d := app.Gem.DiscoveredModels(); len(d) > 0 {
		log.Printf("Discovered %d account models via otAQ7b", len(d))
	}

	modelKeys := make([]string, 0, len(models.MODELS))
	for k := range models.MODELS {
		modelKeys = append(modelKeys, k)
	}

	cookieStatus := "none (anonymous)"
	if len(cookieFiles) > 0 {
		refreshNote := "auto-refresh off"
		if cfg.CookieRefreshMin > 0 {
			refreshNote = fmt.Sprintf("auto-refresh %dm", cfg.CookieRefreshMin)
		}
		info, loadErr := app.Gem.Cookies.Load()
		if loadErr != nil || info.Cookie == "" {
			log.Printf("WARNING: Cookie file configured (%s) could not be loaded (%v); running in anonymous mode.", cookieFiles[0], loadErr)
		} else {
			cookieStatus = fmt.Sprintf("yes (%s; %d account(s), %s)", strings.Join(cookieFiles, ", "), len(cookieFiles), refreshNote)
			if capVal := app.Gem.AccountCapacity(); capVal <= 1 {
				log.Printf("WARNING: Cookie loaded (%s) but account capacity=%d (free/anonymous fallback). Check __Secure-1PSIDTS / __Secure-1PSIDCC.", cookieFiles[0], capVal)
			}
		}
	}

	aiStudioStatus := "off (no ai_studio_api_keys)"
	if app.AIStudio != nil && app.AIStudio.Enabled() {
		aiStudioStatus = fmt.Sprintf("yes (%d key(s); haiku -> %s; cooldown=on, search=%v, strip_tools=%v)",
			app.AIStudio.KeyCount(), strings.Join(app.AIStudio.Models(), " -> "),
			cfg.AIStudioGoogleSearch, cfg.AIStudioStripTools)
	}

	proxyStatus := cfg.Proxy
	if proxyStatus == "" {
		proxyStatus = "system env"
	}

	impersonateStatus := cfg.Impersonate
	if impersonateStatus == "" {
		impersonateStatus = "none (stdlib)"
	}

	temporaryStatus := "no"
	if cfg.TemporaryChats {
		temporaryStatus = "yes"
	}

	fmt.Printf("gemini-web2api %s\n", currentVersion)
	fmt.Printf("  Listening:   http://%s:%d\n", cfg.Host, cfg.Port)
	fmt.Printf("  Base URL:    http://localhost:%d/v1\n", cfg.Port)
	fmt.Printf("  Models:      %s\n", strings.Join(modelKeys, ", "))
	fmt.Printf("  Cookie:      %s\n", cookieStatus)
	fmt.Printf("  AI Studio:   %s\n", aiStudioStatus)
	fmt.Printf("  Proxy:       %s\n", proxyStatus)
	fmt.Printf("  Impersonate: %s\n", impersonateStatus)
	fmt.Printf("  Temporary:   %s\n", temporaryStatus)
	fmt.Println()

	srv := &http.Server{
		Addr:              fmt.Sprintf("%s:%d", cfg.Host, cfg.Port),
		Handler:           app.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		WriteTimeout:      0,
	}

	stopCtx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	app.Gem.StartCookieRefresher(stopCtx)

	go func() {
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("Server failed: %v", err)
		}
	}()

	<-stopCtx.Done()
	log.Println("Shutting down server gracefully...")

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Printf("Server forced shutdown: %v", err)
	}

	log.Println("Stopped.")
}