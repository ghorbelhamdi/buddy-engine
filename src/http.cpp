// SPDX-License-Identifier: Apache-2.0
#include "response.hpp"
#include "../vendor/httplib.h"
#include <atomic>
#include <csignal>
#include <chrono>
#include <thread>
#include <ctime>
namespace {
// The engine's reason for a failed request: to stderr and, with BUDDY_ERROR_LOG, appended to that file (the app's
// own log is private; this one sits next to the models). Never the prompt.
void failure(const char* what) {
    std::fprintf(stderr,"generation failed: %s\n",what);
    if(const char* path=std::getenv("BUDDY_ERROR_LOG"))
        if(FILE* f=std::fopen(path,"a")) {
            std::time_t now=std::time(nullptr);
            char when[32]; std::strftime(when,sizeof when,"%Y-%m-%dT%H:%M:%SZ",std::gmtime(&now));
            std::fprintf(f,"%s generation failed: %s\n",when,what);
            std::fclose(f);
        }
}
}

namespace buddy::service {
namespace {
using HttpResponse=httplib::Response;
using HttpRequest=httplib::Request;
using Result=httplib::Server::HandlerResponse;
void json(HttpResponse& res,const Json& value) {
    res.set_content(dump(value),"application/json");
}
Json error(const char* message,const char* type) {
    return {{"error",{{"message",message},{"type",type}}}};
}
void reject(HttpResponse& res,int status,const char* message) {
    res.status=status;
    json(res,error(message,status>=500?"server_error":"invalid_request_error"));
}
bool authorized(const HttpRequest& r,View expected) {
    if(r.get_header_value_count("Authorization")!=1) return false;
    auto supplied=r.get_header_value("Authorization");
    if(supplied.size()!=expected.size()) return false;
    unsigned diff=0;
    for(size_t i=0;i<expected.size();++i) diff|=unsigned(supplied[i]^expected[i]);
    return diff==0;
}
struct Lease {
    std::atomic_flag& busy;
    bool held;
    explicit Lease(std::atomic_flag& b):busy(b),held(!b.test_and_set()){}
    // The response provider may stay alive after a new client takes the
    // slot. Retiring this lease twice must never clear a newer reservation.
    void release() {
        if(held) {
            held=false;
            busy.clear();
        }
    }
    ~Lease(){release();}
};
}

void serve(int port,const std::string& alias,Prepare prepare,Warm warm,Family model) {
    const char* key=std::getenv("BUDDY_ENGINE_KEY");
    require(key && *key,"serve requires BUDDY_ENGINE_KEY");
    std::string expected=std::string("Bearer ")+key;
    std::signal(SIGPIPE,SIG_IGN);
    std::atomic_flag busy{};
    std::atomic<bool> warming{false},wanted{false};   // a warm-up holds the model; a chat request asks it to give way
    std::atomic<bool> waiting{false};                 // a chat request is waiting for the model
    auto serial=uint64_t(std::chrono::system_clock::now().time_since_epoch().count());
    httplib::Server server;
    server.new_task_queue=[](){return new httplib::ThreadPool(3,3,8);};
    server.set_keep_alive_max_count(1);
    server.set_payload_max_length(2u<<20);
    server.set_read_timeout(10);
    server.set_write_timeout(15);
    server.set_pre_routing_handler([&](const HttpRequest& r,HttpResponse& res){
        res.set_header("Cache-Control","no-store");
        if(r.path=="/health" && r.method=="GET") return Result::Unhandled;
        if(!authorized(r,expected)) {
            reject(res,401,"Invalid API key");
            return Result::Handled;
        }
        return Result::Unhandled;
    });
    server.Get("/health",[](const HttpRequest&,HttpResponse& res){json(res,{{"status","ok"}});});
    server.Get("/v1/models",[&](const HttpRequest&,HttpResponse& res){
        json(res,{{"object","list"},{"data",Json::array({{{"id",alias},{"object","model"},{"owned_by","local"}}})}});
    });
    server.Post("/buddy/warm",[&](const HttpRequest&,HttpResponse& res) {
        if(!warm) {json(res,{{"warmed",false}});return;}
        Lease lease(busy);
        if(!lease.held) {reject(res,503,"Model busy");return;}
        wanted=false; warming=true;   // (in this order: a stop that sees warming set is never cleared again)
        struct Done { std::atomic<bool>& w; ~Done() {w=false;} } done{warming};
        try {
            bool did=warm([&] {if(wanted) throw Disconnected{};});
            json(res,{{"warmed",did}});
        } catch(const Disconnected&) {
            std::fprintf(stderr,"system_cache warm_up gave way to a chat\n");
            json(res,{{"warmed",false},{"interrupted",true}});
        } catch(...) {
            try {throw;} catch(const std::exception& e) {failure(e.what());} catch(...) {failure("unknown exception");}
            reject(res,500,"Warm-up failed");
        }
    });
    // the app's Stop on a warm-up: it ends within a step, as when a chat asks for the model
    server.Post("/buddy/warm/stop",[&](const HttpRequest&,HttpResponse& res) {
        if(warming) wanted=true;
        json(res,{{"stopping",warming.load()}});
    });
    server.Post("/v1/chat/completions",[&](const HttpRequest& r,HttpResponse& res) {
        auto lease=std::make_shared<Lease>(busy);
        // Busy: a warm-up gives way (asked to stop, a few steps at most); a request whose client just went (the app's
        // warm-up run, stopped for this chat) ends within a step. Wait for the model up to 30 s before refusing.
        // One request waits at a time: the pool has three threads, and /health must still be answered.
        if(!lease->held && !waiting.exchange(true)) {
            struct Waited { std::atomic<bool>& w; ~Waited() {w=false;} } waited{waiting};
            for(int i=0;!lease->held && i<600;i++) {
                if(r.is_connection_closed && r.is_connection_closed()) break;   // (its client left: the place is free)
                if(warming) wanted=true;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                lease=std::make_shared<Lease>(busy);
            }
        }
        if(!lease->held) {reject(res,503,"Model busy");return;}
        try {
            auto req=std::make_shared<Request>(parse(r.body),model);
            auto job=prepare(req->chat,req->limit);
            std::string id=std::to_string(++serial);
            Check check=[closed=r.is_connection_closed]() {
                if(closed()) throw Disconnected{};
            };
            if(!req->stream) {
                json(res,Reply(*req,job,alias,id,{}).run(check));
                return;
            }
            // A client may immediately follow a terminal event with a tool
            // response. Release after inference and before emitting that event.
            res.set_chunked_content_provider("text/event-stream",
                [lease,req,job=std::move(job),check,id,alias](size_t,httplib::DataSink& sink) {
                    auto write=[&](const std::string& body) {
                        auto event="data: "+body+"\n\n";
                        if(!sink.write(event.data(),event.size())) throw Disconnected{};
                    };
                    // comment lines, as the ping below: clients that don't know them skip them
                    auto draft=[&](View piece) {
                        auto line=": call "+id+" "+dump(Json(std::string(piece)))+"\n\n";
                        if(!sink.write(line.data(),line.size())) throw Disconnected{};
                    };
                    try {
                        // Keep the HTTP stream alive during a long first prefill.
                        using Clock=std::chrono::steady_clock;
                        auto last=Clock::now();
                        Reply(*req,job,alias,id,write,draft).run([&] {
                            check();
                            auto now=Clock::now();
                            if(now-last>=std::chrono::seconds(2)) {   // (also how a client behind a relay is found gone)
                                constexpr View ping=": working\n\n";
                                if(!sink.write(ping.data(),ping.size())) throw Disconnected{};
                                last=now;
                            }
                        },[&]{lease->release();});
                    } catch(const Disconnected&) {lease->release();return false;}
                    catch(...) {
                        // the engine's reason goes to the log (never the prompt), the client gets a generic error
                        try {throw;} catch(const std::exception& e) {failure(e.what());} catch(...) {failure("unknown exception");}
                        lease->release();
                        try {
                            write(dump(error("Generation interrupted","server_error")));
                            write("[DONE]");
                        } catch(...) {return false;}
                    }
                    sink.done();
                    return true;
                });
        } catch(const BadRequest& e) {reject(res,400,e.what());}
        catch(const Json::exception&) {reject(res,400,"Invalid chat request");}
        catch(const Disconnected&) {res.status=499;}
        catch(...) {
            try {throw;} catch(const std::exception& e) {failure(e.what());} catch(...) {failure("unknown exception");}
            reject(res,500,"Generation interrupted");
        }
    });
    if(!port) port=server.bind_to_any_port("127.0.0.1");
    else require(server.bind_to_port("127.0.0.1",port),"cannot bind local server port");
    require(port>0,"cannot allocate local server port");
    std::fprintf(stderr,"buddy-engine listening 127.0.0.1:%d\n",port);
    require(server.listen_after_bind(),"local server failed");
}
}
